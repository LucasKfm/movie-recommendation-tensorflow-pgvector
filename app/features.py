"""Codificação de filmes em vetores numéricos.

Mesma ideia do exemplo do e-commerce: o modelo não vê texto, só um vetor com
features normalizadas (0-1) e multiplicadas por um peso que define a importância
de cada grupo. O vetor do usuário vive no MESMO espaço: é a média dos vetores
dos filmes que ele assistiu. Por isso a busca por similaridade no pgvector faz
sentido (usuário e filme são comparáveis).
"""
import json
import math

import numpy as np

WEIGHTS = {
    "genre": 0.50,
    "language": 0.15,
    "mpa": 0.10,
    "year": 0.20,
    "rating": 0.20,
    "popularity": 0.15,
    "runtime": 0.05,
}

N_LANGUAGES = 12
N_MPA = 8


def _norm(value, lo, hi):
    return (value - lo) / ((hi - lo) or 1)


def build_context(movies: list[dict], users: list[dict]) -> dict:
    """Aprende, a partir do catálogo, os índices e limites usados na normalização."""
    def top(key, n):
        counts: dict[str, int] = {}
        for m in movies:
            for v in m[key]:
                counts[v] = counts.get(v, 0) + 1
        return [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:n]]

    genres = sorted({g for m in movies for g in m["genres"]})
    mpa_counts: dict[str, int] = {}
    for m in movies:
        if m["mpa"]:
            mpa_counts[m["mpa"]] = mpa_counts.get(m["mpa"], 0) + 1
    mpas = [k for k, _ in sorted(mpa_counts.items(), key=lambda kv: -kv[1])[:N_MPA]]

    years = [m["year"] for m in movies]
    runtimes = [m["duration_min"] for m in movies]
    logv = [math.log10(m["votes"]) for m in movies]
    ages = [u["age"] for u in users]
    return {
        "genres": genres,
        "languages": top("languages", N_LANGUAGES),
        "mpas": mpas,
        "year": [min(years), max(years)],
        "runtime": [min(runtimes), 240],
        "popularity": [min(logv), max(logv)],
        "age": [min(ages), max(ages)],
        "dimensions": 4 + len(genres) + N_LANGUAGES + len(mpas),
    }


def encode_movie(m: dict, ctx: dict) -> np.ndarray:
    genres = np.zeros(len(ctx["genres"]), dtype="float32")
    for g in m["genres"]:
        genres[ctx["genres"].index(g)] = 1.0
    if genres.sum():
        genres /= math.sqrt(genres.sum())  # filme com muitos gêneros não "pesa" mais

    langs = np.zeros(len(ctx["languages"]), dtype="float32")
    for l in m["languages"]:
        if l in ctx["languages"]:
            langs[ctx["languages"].index(l)] = 1.0
    mpa = np.zeros(len(ctx["mpas"]), dtype="float32")
    if m["mpa"] in ctx["mpas"]:
        mpa[ctx["mpas"].index(m["mpa"])] = 1.0

    clip = lambda x: min(max(x, 0.0), 1.0)
    scalars = np.array([
        clip(_norm(m["year"], *ctx["year"])) * WEIGHTS["year"],
        clip(_norm(m["rating"], 1, 10)) * WEIGHTS["rating"],
        clip(_norm(math.log10(m["votes"]), *ctx["popularity"])) * WEIGHTS["popularity"],
        clip(_norm(m["duration_min"], *ctx["runtime"])) * WEIGHTS["runtime"],
    ], dtype="float32")

    return np.concatenate([
        scalars, genres * WEIGHTS["genre"], langs * WEIGHTS["language"], mpa * WEIGHTS["mpa"],
    ])


def encode_age(age: float, ctx: dict) -> float:
    return float(_norm(age, *ctx["age"]))


def save_context(ctx: dict, path) -> None:
    path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2))


def load_context(path) -> dict:
    return json.loads(path.read_text())
