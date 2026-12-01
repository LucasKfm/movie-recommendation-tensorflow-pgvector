"""Carrega o CSV do Kaggle no Postgres e gera usuários sintéticos.

O dataset só tem metadados de filmes (não há usuários nem avaliações), então
criamos usuários fictícios com gostos definidos (gêneros favoritos + época
preferida ligada à idade) e sorteamos um histórico coerente com esse gosto.
Assim o modelo tem um padrão real para aprender e dá para medir se acertou.

Uso: python -m app.ingest
"""
import ast
import math
import re

import numpy as np
import pandas as pd

from .config import CSV_PATH, HELD_OUT_FRACTION, MIN_VOTES, N_USERS, SEED
from .db import connect

FIRST = ["Ana", "Bruno", "Carla", "Daniel", "Eduarda", "Felipe", "Gabriela", "Henrique", "Isabela", "João",
         "Karina", "Lucas", "Mariana", "Nicolas", "Olívia", "Pedro", "Quésia", "Rafael", "Sofia", "Thiago",
         "Úrsula", "Vinícius", "Wesley", "Ximena", "Yasmin", "Zeca", "Beatriz", "Caio", "Débora", "Eduardo"]
LAST = ["Lima", "Ferreira", "Souza", "Oliveira", "Santos", "Pereira", "Costa", "Rodrigues", "Almeida", "Nascimento",
        "Carvalho", "Gomes", "Martins", "Araújo", "Ribeiro", "Barbosa", "Rocha", "Dias", "Moreira", "Cardoso"]


def parse_votes(s):
    if pd.isna(s):
        return None
    s = str(s).replace(",", "")
    mult = {"K": 1e3, "M": 1e6}.get(s[-1], 1)
    return float(s[:-1] if s[-1] in "KM" else s) * mult


def parse_duration(s):
    if pd.isna(s):
        return None
    h = re.search(r"(\d+)h", s)
    m = re.search(r"(\d+)m", s)
    return (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)


def parse_list(s):
    if pd.isna(s):
        return []
    try:
        return [str(x) for x in ast.literal_eval(s)]
    except (ValueError, SyntaxError):
        return []


def load_movies() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["votes"] = df["votes"].map(parse_votes)
    df["duration_min"] = df["duration"].map(parse_duration)
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    for col in ("genres", "languages", "directors", "stars", "countries_origin"):
        df[col] = df[col].map(parse_list)
    df = df[(df.votes >= MIN_VOTES) & df.rating.notna() & df.year.notna() & df.duration_min.notna()
            & (df.genres.str.len() > 0)].copy()
    df["languages"] = df["languages"].map(lambda l: [x for x in l if x != "None"])
    df["year"] = df["year"].astype(int)
    df["duration_min"] = df["duration_min"].astype(int)
    df["votes"] = df["votes"].astype(int)
    df["mpa"] = df["mpa"].where(df["mpa"].notna(), None)
    return df.reset_index(drop=True)


def create_schema(conn):
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("DROP TABLE IF EXISTS watches, users, movies CASCADE")
    conn.execute("""
        CREATE TABLE movies (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, year INT, duration_min INT, mpa TEXT,
            rating REAL, votes INT, description TEXT, link TEXT,
            genres TEXT[], languages TEXT[], directors TEXT[], stars TEXT[], countries TEXT[]
        )""")
    conn.execute("CREATE TABLE users (id SERIAL PRIMARY KEY, name TEXT NOT NULL, age INT NOT NULL, tastes TEXT[])")
    conn.execute("""
        CREATE TABLE watches (
            user_id INT REFERENCES users(id) ON DELETE CASCADE,
            movie_id TEXT REFERENCES movies(id) ON DELETE CASCADE,
            held_out BOOLEAN NOT NULL DEFAULT FALSE,   -- escondido do treino, usado só na avaliação
            watched_at TIMESTAMPTZ DEFAULT now(),
            PRIMARY KEY (user_id, movie_id)
        )""")


def insert_movies(conn, df):
    rows = [
        (r.id, r.title, r.year, r.duration_min, r.mpa, float(r.rating), r.votes,
         None if pd.isna(r.description) else r.description, r.movie_link,
         r.genres, r.languages, r.directors, r.stars, r.countries_origin)
        for r in df.itertuples()
    ]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO movies VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)


def synth_users(df: pd.DataFrame, rng: np.random.Generator):
    all_genres = df["genres"].explode().value_counts()
    genre_names = [g for g in all_genres.index if all_genres[g] >= 100]
    genre_p = np.array([all_genres[g] for g in genre_names], dtype=float) ** 0.5
    genre_p /= genre_p.sum()

    years = df["year"].to_numpy()
    base = (np.log10(df["votes"].to_numpy()) - 3) * (df["rating"].to_numpy() / 10) ** 3
    movie_genres = [set(g) for g in df["genres"]]

    users, watches = [], []
    for uid in range(1, N_USERS + 1):
        age = int(np.clip(rng.normal(34, 12), 16, 75))
        fav = list(rng.choice(genre_names, size=rng.integers(2, 4), replace=False, p=genre_p))
        # a época preferida acompanha a idade: gente mais velha assiste mais filmes antigos
        era_center = 2025 - rng.normal(0.55 * (age - 15), 6) - 3
        genre_fit = np.array([len(set(fav) & g) / len(fav) for g in movie_genres])
        affinity = (0.05 + genre_fit) ** 2 * np.exp(-np.abs(years - era_center) / 18) * base
        p = affinity ** 1.3
        p /= p.sum()

        n = 0 if rng.random() < 0.04 else int(np.clip(rng.lognormal(3.1, 0.4), 8, 70))  # 4% sem histórico (cold start)
        picked = rng.choice(len(df), size=n, replace=False, p=p) if n else []
        users.append((uid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", age, fav))
        n_hold = int(round(n * HELD_OUT_FRACTION)) if n >= 10 else 0
        for i, idx in enumerate(picked):
            watches.append((uid, df.id.iloc[idx], i < n_hold))
    return users, watches


def main():
    rng = np.random.default_rng(SEED)
    print("Lendo CSV...")
    df = load_movies()
    print(f"{len(df)} filmes no catálogo (>= {MIN_VOTES} votos)")
    users, watches = synth_users(df, rng)

    with connect(vector=False) as conn:
        create_schema(conn)
        insert_movies(conn, df)
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO users (id, name, age, tastes) VALUES (%s,%s,%s,%s)", users)
            cur.executemany("INSERT INTO watches (user_id, movie_id, held_out) VALUES (%s,%s,%s)", watches)
        conn.execute("SELECT setval('users_id_seq', (SELECT max(id) FROM users))")
    print(f"{len(users)} usuários sintéticos, {len(watches)} sessões de filmes assistidos")


if __name__ == "__main__":
    main()
