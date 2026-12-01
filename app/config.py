from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "final_dataset.csv"
MODELS_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"

DB_DSN = "postgresql://movies:movies@localhost:5433/movies"

MIN_VOTES = 10_000        # só filmes com votos suficientes entram no catálogo
N_USERS = 2_000           # usuários sintéticos
HELD_OUT_FRACTION = 0.2   # % do histórico escondido para medir a qualidade do modelo
CANDIDATES = 200          # quantos filmes o pgvector devolve antes do predict()
SEED = 42
