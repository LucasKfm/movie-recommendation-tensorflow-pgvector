"""Recomendação "de produção": tudo é lido do Postgres/pgvector a cada chamada.

  1. busca o vetor do usuário no banco (users.embedding)
  2. pgvector devolve os CANDIDATES filmes mais próximos (índice HNSW, distância cosseno)
  3. model.predict() pontua cada par (usuário, filme) só nesses candidatos
  4. ordena pelo score e devolve o top-K

É exatamente o que o comentário do exemplo original sugeria: "encontre os 200
produtos mais próximos do vetor do usuário e rode predict apenas neles".
"""
import os
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from pgvector.psycopg import register_vector  # noqa: F401  (usado via connect)

from .config import CANDIDATES, MODELS_DIR
from .db import connect
from .features import encode_age, load_context

MOVIE_COLS = "m.id, m.title, m.year, m.duration_min, m.mpa, m.rating, m.votes, m.description, m.link, m.genres, m.directors, m.stars"
MOVIE_KEYS = ["id", "title", "year", "duration_min", "mpa", "rating", "votes", "description", "link",
              "genres", "directors", "stars"]


def _np(v) -> np.ndarray:
    """pgvector devolve numpy ou Vector dependendo da versão do adaptador."""
    return (v.to_numpy() if hasattr(v, "to_numpy") else np.asarray(v)).astype("float32")


def _movie(row) -> dict:
    d = dict(zip(MOVIE_KEYS, row))
    d["stars"] = (d["stars"] or [])[:4]
    d["directors"] = d["directors"] or []
    return d


class Recommender:
    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._ctx = None

    @property
    def ready(self) -> bool:
        return (MODELS_DIR / "model.keras").exists() and (MODELS_DIR / "context.json").exists()

    def load(self):
        import keras
        with self._lock:
            self._model = keras.models.load_model(MODELS_DIR / "model.keras")
            self._ctx = load_context(MODELS_DIR / "context.json")

    def _ensure(self):
        if self._model is None:
            self.load()

    # ------------------------------------------------------------------ usuário
    def refresh_user_vector(self, conn, user_id: int):
        """Recalcula users.embedding = média dos vetores dos filmes assistidos (feito no próprio banco)."""
        conn.execute("""
            UPDATE users SET embedding = (
                SELECT avg(m.embedding) FROM watches w JOIN movies m ON m.id = w.movie_id
                WHERE w.user_id = %s AND NOT w.held_out)
            WHERE id = %s""", (user_id, user_id))

    # ---------------------------------------------------------------- recomendar
    def recommend(self, user_id: int, k: int = 12) -> dict:
        self._ensure()
        t0 = time.perf_counter()
        with connect() as conn:
            row = conn.execute("SELECT age, embedding FROM users WHERE id = %s", (user_id,)).fetchone()
            if row is None:
                raise KeyError(user_id)
            age, user_vec = row
            held = {r[0] for r in conn.execute(
                "SELECT movie_id FROM watches WHERE user_id = %s AND held_out", (user_id,))}

            if user_vec is None:  # cold start: sem histórico não existe vetor de gosto
                rows = conn.execute(f"""
                    SELECT {MOVIE_COLS} FROM movies m ORDER BY log(m.votes) * m.rating DESC LIMIT %s""", (k,)).fetchall()
                return {"strategy": "cold_start", "candidates": 0, "ms": {"total": round((time.perf_counter() - t0) * 1000, 1)},
                        "recommendations": [{**_movie(r), "score": None, "similarity": None, "hit": False} for r in rows]}

            t1 = time.perf_counter()
            conn.execute("SET hnsw.ef_search = 400")
            rows = conn.execute(f"""
                SELECT {MOVIE_COLS}, m.embedding, 1 - (m.embedding <=> %s) AS similarity
                FROM movies m
                WHERE m.id NOT IN (SELECT movie_id FROM watches WHERE user_id = %s AND NOT held_out)
                ORDER BY m.embedding <=> %s LIMIT %s""", (user_vec, user_id, user_vec, CANDIDATES)).fetchall()
            t2 = time.perf_counter()

        movie_vecs = np.stack([_np(r[-2]) for r in rows])
        n = len(rows)
        with self._lock:
            scores = self._model.predict({
                "user": np.tile(_np(user_vec), (n, 1)),
                "movie": movie_vecs,
                "age": np.full((n, 1), encode_age(age, self._ctx), "float32"),
            }, verbose=0, batch_size=n)[:, 0]
        t3 = time.perf_counter()

        order = np.argsort(-scores)[:k]
        recs = [{**_movie(rows[i][:-2]), "score": float(scores[i]), "similarity": float(rows[i][-1]),
                 "hit": rows[i][0] in held} for i in order]
        return {"strategy": "pgvector+predict", "candidates": n,
                "ms": {"pgvector": round((t2 - t1) * 1000, 1), "predict": round((t3 - t2) * 1000, 1),
                       "total": round((time.perf_counter() - t0) * 1000, 1)},
                "recommendations": recs}


recommender = Recommender()
