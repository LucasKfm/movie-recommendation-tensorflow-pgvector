"""Treina a rede neural e grava os vetores de filmes e usuários no pgvector.

Fluxo (equivale ao worker do exemplo em TensorFlow.js, mas com banco de vetores):
  1. lê filmes / usuários / histórico do Postgres
  2. codifica cada filme em vetor; vetor do usuário = média dos filmes assistidos
  3. treina uma rede (usuário, filme) -> probabilidade de o usuário querer o filme
  4. grava os vetores em movies.embedding / users.embedding (+ índice HNSW)
  5. mede hit-rate@10 nos filmes que foram escondidos do treino

Uso: python -m app.train
"""
import json
import math
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import CANDIDATES, MODELS_DIR, SEED
from .db import connect
from .features import build_context, encode_age, encode_movie, save_context

NEGATIVES_PER_POSITIVE = 4
EPOCHS = 20
TOP_K = 10


def build_model(dim: int) -> keras.Model:
    user = keras.Input(shape=(dim,), name="user")
    movie = keras.Input(shape=(dim,), name="movie")
    age = keras.Input(shape=(1,), name="age")
    # concatenar usuário+filme (como no exemplo original) e adicionar o produto
    # elemento a elemento, que ajuda a rede a enxergar "o gosto bate com o filme?"
    x = keras.layers.Concatenate()([user, movie, keras.layers.Multiply()([user, movie]), age])
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model([user, movie, age], out)
    model.compile(optimizer=keras.optimizers.Adam(0.003), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return model


def load_data(conn):
    cols = ["id", "title", "year", "duration_min", "mpa", "rating", "votes", "genres", "languages"]
    movies = [dict(zip(cols, r)) for r in conn.execute(f"SELECT {','.join(cols)} FROM movies ORDER BY id")]
    users = [dict(id=i, age=a) for i, a in conn.execute("SELECT id, age FROM users ORDER BY id")]
    watches = conn.execute("SELECT user_id, movie_id, held_out FROM watches").fetchall()
    return movies, users, watches


def make_pairs(M, movie_idx, ages, watches, rng, popularity):
    """Monta (usuário, filme, idade) -> 0/1 com amostragem de negativos."""
    n_users, d = len(ages), M.shape[1]
    train = {u: [] for u in range(n_users)}
    seen = {u: set() for u in range(n_users)}
    for uid, mid, held in watches:
        u, m = uid - 1, movie_idx[mid]
        seen[u].add(m)
        if not held:
            train[u].append(m)

    sums = np.zeros((n_users, d), dtype="float32")
    counts = np.zeros(n_users, dtype="float32")
    for u, ms in train.items():
        if ms:
            sums[u] = M[ms].sum(0)
            counts[u] = len(ms)

    U, V, A, y = [], [], [], []
    pop_p = popularity / popularity.sum()
    for u, ms in train.items():
        if len(ms) < 3:
            continue
        full_mean = sums[u] / counts[u]
        for m in ms:
            # leave-one-out: o filme que queremos prever não entra na média do usuário
            U.append((sums[u] - M[m]) / (counts[u] - 1)); V.append(M[m]); A.append(ages[u]); y.append(1)
            for j in range(NEGATIVES_PER_POSITIVE):
                while True:
                    neg = int(rng.integers(len(M))) if j % 2 == 0 else int(rng.choice(len(M), p=pop_p))
                    if neg not in seen[u]:
                        break
                U.append(full_mean); V.append(M[neg]); A.append(ages[u]); y.append(0)
    return (np.array(U, "float32"), np.array(V, "float32"), np.array(A, "float32")[:, None],
            np.array(y, "float32")), sums, counts


def evaluate(model, M, sums, counts, ages, watches, movie_idx, popularity):
    held = {}
    seen = {}
    for uid, mid, h in watches:
        u, m = uid - 1, movie_idx[mid]
        seen.setdefault(u, set())
        if h:
            held.setdefault(u, set()).add(m)
        else:
            seen[u].add(m)
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    stats = {"model": [0, 0], "retrieval": [0, 0], "popularity": [0, 0]}
    users = sorted(held)[:500]
    for u in users:
        uv = sums[u] / counts[u]
        mask = np.zeros(len(M), bool); mask[list(seen[u])] = True
        sim = Mn @ (uv / max(np.linalg.norm(uv), 1e-9)); sim[mask] = -1
        cand = np.argsort(-sim)[:CANDIDATES]
        scores = model.predict({"user": np.tile(uv, (len(cand), 1)), "movie": M[cand],
                                "age": np.full((len(cand), 1), ages[u], "float32")}, verbose=0)[:, 0]
        pop = np.where(mask, -1, popularity)
        picks = {"model": cand[np.argsort(-scores)[:TOP_K]], "retrieval": cand[:TOP_K],
                 "popularity": np.argsort(-pop)[:TOP_K]}
        for name, p in picks.items():
            hits = len(held[u] & set(p.tolist()))
            stats[name][0] += hits > 0
            stats[name][1] += hits / min(len(held[u]), TOP_K)
    n = len(users)
    return {"users_evaluated": n, "top_k": TOP_K,
            **{f"{k}_hit_rate": round(v[0] / n, 4) for k, v in stats.items()},
            **{f"{k}_recall": round(v[1] / n, 4) for k, v in stats.items()}}


def write_embeddings(conn, movies, M, dim):
    conn.execute("ALTER TABLE movies DROP COLUMN IF EXISTS embedding")
    conn.execute("ALTER TABLE users DROP COLUMN IF EXISTS embedding")
    conn.execute(f"ALTER TABLE movies ADD COLUMN embedding vector({dim})")
    conn.execute(f"ALTER TABLE users ADD COLUMN embedding vector({dim})")
    from pgvector.psycopg import register_vector
    register_vector(conn)
    with conn.cursor() as cur:
        cur.executemany("UPDATE movies SET embedding = %s WHERE id = %s",
                        [(M[i], m["id"]) for i, m in enumerate(movies)])
    # vetor do usuário = média (nativa do pgvector) dos filmes assistidos, sem os escondidos
    conn.execute("""
        UPDATE users u SET embedding = s.avg FROM (
            SELECT w.user_id, avg(m.embedding) AS avg FROM watches w JOIN movies m ON m.id = w.movie_id
            WHERE NOT w.held_out GROUP BY w.user_id) s
        WHERE u.id = s.user_id""")
    conn.execute("CREATE INDEX movies_embedding_hnsw ON movies USING hnsw (embedding vector_cosine_ops)")


def run(progress=lambda event: None) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    tf.keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)

    progress({"type": "stage", "message": "Lendo filmes, usuários e histórico do Postgres..."})
    with connect(vector=False) as conn:
        movies, users, watches = load_data(conn)

    ctx = build_context(movies, users)
    dim = ctx["dimensions"]
    M = np.stack([encode_movie(m, ctx) for m in movies]).astype("float32")
    movie_idx = {m["id"]: i for i, m in enumerate(movies)}
    ages = np.array([encode_age(u["age"], ctx) for u in users], dtype="float32")
    popularity = np.array([math.log10(m["votes"]) * m["rating"] for m in movies])
    progress({"type": "stage", "message": f"{len(movies)} filmes codificados em vetores de {dim} dimensões"})

    (U, V, A, y), sums, counts = make_pairs(M, movie_idx, ages, watches, rng, popularity)
    progress({"type": "stage", "message": f"{len(y):,} pares de treino ({int(y.sum()):,} positivos)"})

    model = build_model(dim)

    class Log(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress({"type": "epoch", "epoch": epoch + 1, "epochs": EPOCHS,
                      "loss": float(logs["loss"]), "accuracy": float(logs["accuracy"]),
                      "val_loss": float(logs["val_loss"]), "val_auc": float(logs["val_auc"])})

    model.fit({"user": U, "movie": V, "age": A}, y, epochs=EPOCHS, batch_size=256, shuffle=True,
              validation_split=0.1, verbose=0,
              callbacks=[Log(), keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                              restore_best_weights=True)])

    progress({"type": "stage", "message": "Gravando vetores no pgvector (filmes, usuários, índice HNSW)..."})
    with connect(vector=False) as conn:
        write_embeddings(conn, movies, M, dim)

    progress({"type": "stage", "message": "Avaliando nos filmes escondidos do treino..."})
    metrics = evaluate(model, M, sums, counts, ages, watches, movie_idx, popularity)
    metrics["train_seconds"] = round(time.time() - t0, 1)
    metrics["pairs"] = int(len(y))

    model.save(MODELS_DIR / "model.keras")
    save_context(ctx, MODELS_DIR / "context.json")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    progress({"type": "done", "metrics": metrics})
    return metrics


if __name__ == "__main__":
    def show(e):
        if e["type"] == "epoch":
            print(f"epoch {e['epoch']:>2}/{e['epochs']}  loss={e['loss']:.4f} acc={e['accuracy']:.3f} "
                  f"val_loss={e['val_loss']:.4f} val_auc={e['val_auc']:.3f}")
        elif e["type"] == "stage":
            print(e["message"])
    print(json.dumps(run(show), indent=2))
