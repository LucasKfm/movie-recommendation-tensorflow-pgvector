import psycopg
from pgvector.psycopg import register_vector

from .config import DB_DSN


def connect(vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(DB_DSN, autocommit=True)
    if vector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            pass  # extensão ainda não criada (antes do ingest)
    return conn
