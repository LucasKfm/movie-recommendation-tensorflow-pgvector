"""API + interface web.   Uso: uvicorn app.server:app --port 8000"""
import json
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import MODELS_DIR, WEB_DIR
from .db import connect
from .recommender import MOVIE_COLS, _movie, recommender

app = FastAPI(title="Movie Recommendation")

train_state = {"running": False, "log": [], "metrics": None, "error": None}


def _db_ready(conn) -> bool:
    return conn.execute("SELECT to_regclass('public.movies')").fetchone()[0] is not None


@app.get("/api/status")
def status():
    info = {"db": False, "movies": 0, "users": 0, "watches": 0, "vectors": False,
            "model": recommender.ready, "metrics": None}
    try:
        with connect() as conn:
            info["db"] = True
            if _db_ready(conn):
                info["movies"] = conn.execute("SELECT count(*) FROM movies").fetchone()[0]
                info["users"] = conn.execute("SELECT count(*) FROM users").fetchone()[0]
                info["watches"] = conn.execute("SELECT count(*) FROM watches").fetchone()[0]
                info["vectors"] = bool(conn.execute(
                    "SELECT count(*) FROM information_schema.columns WHERE table_name='movies' AND column_name='embedding'"
                ).fetchone()[0])
    except Exception as e:  # banco fora do ar
        info["error"] = str(e).splitlines()[0]
    mf = MODELS_DIR / "metrics.json"
    if mf.exists():
        info["metrics"] = json.loads(mf.read_text())
    return info


@app.get("/api/users")
def list_users(q: str = "", limit: int = 60):
    with connect(vector=False) as conn:
        rows = conn.execute("""
            SELECT u.id, u.name, u.age, count(w.movie_id) FILTER (WHERE NOT w.held_out)
            FROM users u LEFT JOIN watches w ON w.user_id = u.id
            WHERE u.name ILIKE %s OR u.id::text = %s GROUP BY u.id ORDER BY u.id LIMIT %s""",
                            (f"%{q}%", q, limit)).fetchall()
    return [{"id": i, "name": n, "age": a, "watched": c} for i, n, a, c in rows]


@app.get("/api/users/{user_id}")
def get_user(user_id: int):
    with connect(vector=False) as conn:
        u = conn.execute("SELECT id, name, age, tastes FROM users WHERE id = %s", (user_id,)).fetchone()
        if not u:
            raise HTTPException(404, "Usuário não encontrado")
        rows = conn.execute(f"""
            SELECT {MOVIE_COLS} FROM watches w JOIN movies m ON m.id = w.movie_id
            WHERE w.user_id = %s AND NOT w.held_out ORDER BY w.watched_at DESC, m.rating DESC""", (user_id,)).fetchall()
    return {"id": u[0], "name": u[1], "age": u[2], "tastes": u[3] or [], "history": [_movie(r) for r in rows]}


@app.get("/api/users/{user_id}/recommendations")
def recommendations(user_id: int, k: int = 12):
    if not recommender.ready:
        raise HTTPException(409, "Modelo ainda não treinado")
    try:
        return recommender.recommend(user_id, k)
    except KeyError:
        raise HTTPException(404, "Usuário não encontrado")


class Watch(BaseModel):
    movie_id: str


@app.post("/api/users/{user_id}/watch")
def watch(user_id: int, body: Watch):
    with connect() as conn:
        conn.execute("""
            INSERT INTO watches (user_id, movie_id, held_out) VALUES (%s, %s, FALSE)
            ON CONFLICT (user_id, movie_id) DO UPDATE SET held_out = FALSE, watched_at = now()""",
                     (user_id, body.movie_id))
        recommender.refresh_user_vector(conn, user_id)
    return {"ok": True}


@app.delete("/api/users/{user_id}/watch/{movie_id}")
def unwatch(user_id: int, movie_id: str):
    with connect() as conn:
        conn.execute("DELETE FROM watches WHERE user_id = %s AND movie_id = %s", (user_id, movie_id))
        recommender.refresh_user_vector(conn, user_id)
    return {"ok": True}


@app.get("/api/movies/search")
def search_movies(q: str, limit: int = 8):
    with connect(vector=False) as conn:
        rows = conn.execute(f"""
            SELECT {MOVIE_COLS} FROM movies m WHERE m.title ILIKE %s ORDER BY m.votes DESC LIMIT %s""",
                            (f"%{q}%", limit)).fetchall()
    return [_movie(r) for r in rows]


# ---------------------------------------------------------------- treino pela UI
def _train_job():
    from . import train

    def on_event(e):
        train_state["log"].append(e)

    try:
        train_state["metrics"] = train.run(on_event)
        recommender.load()
    except Exception as e:
        train_state["error"] = str(e)
    finally:
        train_state["running"] = False


@app.post("/api/train")
def start_training():
    if train_state["running"]:
        raise HTTPException(409, "Treino já em andamento")
    train_state.update(running=True, log=[], metrics=None, error=None)
    threading.Thread(target=_train_job, daemon=True).start()
    return {"ok": True}


@app.get("/api/train/status")
def training_status():
    return train_state


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
