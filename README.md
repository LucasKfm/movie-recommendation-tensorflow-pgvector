# Movie Recommendation — TensorFlow + pgvector

Recomendador de filmes com rede neural (TensorFlow/Keras) e banco de vetores (Postgres + extensão **pgvector**).
Mesma ideia do exemplo de e-commerce em TensorFlow.js: filmes e usuários viram vetores, a rede aprende a prever
"esse usuário vai querer esse filme?", mas aqui o fluxo é de "produção": os vetores ficam no banco e a recomendação
é feita consultando o banco e rodando `predict()`.

## Como funciona

```
final_dataset.csv ──ingest──► Postgres: movies, users (sintéticos), watches
                                   │
                    train ◄────────┘  codifica filmes em vetores (gênero, ano, nota, popularidade, idioma, classificação)
                      │               vetor do usuário = média dos filmes assistidos
                      │               rede: [usuário, filme, usuário×filme, idade] → probabilidade
                      ▼
        movies.embedding / users.embedding (pgvector, índice HNSW) + models/model.keras

recomendar(usuário):
  1. lê users.embedding do banco
  2. pgvector devolve os 200 filmes mais próximos (cosseno), excluindo os já assistidos
  3. model.predict() pontua só esses 200 pares
  4. ordena e devolve o top-K
```

Ao clicar em **Assistir** na interface, o `watches` é atualizado e o vetor do usuário é recalculado no próprio
banco (`avg(embedding)`), sem retreinar o modelo.

### Sobre os dados

O CSV do Kaggle só tem **metadados de filmes** (não há usuários nem avaliações). Por isso `ingest` gera
**2.000 usuários sintéticos**, cada um com gêneros favoritos e época preferida (ligada à idade), e sorteia um
histórico coerente com esse gosto. 20% do histórico de cada usuário fica **escondido** (`held_out`) e não entra no
treino nem no vetor do usuário: serve para medir se o modelo "adivinha" esses filmes (aparecem com ✓ na interface).
O catálogo usa só filmes com ≥ 10.000 votos (~10 mil filmes).

## Base de dados

O dataset **não** está versionado (45 MB). Baixe no Kaggle:
[IMDb Movies by Year (1920–2026)](https://www.kaggle.com/datasets/raedaddala/imdb-movies-by-year-1920-2026)
e salve o CSV na raiz do projeto com o nome `final_dataset.csv`.

## Rodando

Requer Docker e Python 3.11+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

docker compose up -d               # Postgres + pgvector na porta 5433
.venv/bin/python -m app.ingest     # CSV -> Postgres + usuários sintéticos
.venv/bin/python -m app.train      # treina, grava vetores no pgvector e mede a qualidade (~30 s)

.venv/bin/uvicorn app.server:app --port 8000
```

Abra http://localhost:8000. O treino também pode ser disparado pelo botão **Treinar modelo** (com gráfico de loss).

## Resultado de referência

Hit-rate@10 nos filmes escondidos (500 usuários): rede neural **~14%**, só pgvector (cosseno) ~7%,
mais populares ~5%.

## Estrutura

| Arquivo | Papel |
|---|---|
| `app/features.py` | codificação dos filmes em vetores (equivale ao `encodeProduct` do exemplo) |
| `app/ingest.py` | CSV → Postgres e geração dos usuários sintéticos |
| `app/train.py` | treino Keras, gravação dos vetores no pgvector, avaliação |
| `app/recommender.py` | pgvector (candidatos) + `predict()` (ranking) |
| `app/server.py` | API FastAPI + serve a interface |
| `web/` | interface (HTML/CSS/JS puro) |
