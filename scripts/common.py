"""Shared helpers: paths, the database connection, the metrics and the CSV log."""

import csv
import datetime as dt
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("WORK_DIR", ROOT / "work"))
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DIM = 1536


def connect(autocommit=True):
    """Connect with libpq's environment (PGHOST, PGUSER, PGDATABASE, PGSSLMODE; password in ~/.pgpass)."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(autocommit=autocommit, prepare_threshold=0, application_name="hnsw-bench")
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass  # extension not created yet
    return conn


def recall_at_k(returned_ids, true_ids, k):
    """Share of the true top k found in the first k rows returned; missing rows count as misses."""
    return len(set(list(returned_ids)[:k]) & set(list(true_ids)[:k])) / k


def percentile_ms(seconds, p):
    return float(np.percentile(np.asarray(seconds) * 1000.0, p))


def top_k_cosine(queries, base, ids, k, chunk=100_000):
    """Exact top k ids per query by cosine distance (smallest first), scanning base in chunks."""
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    best_sim = np.full((len(q), 0), -np.inf, dtype=np.float32)
    best_ids = np.zeros((len(q), 0), dtype=np.int64)
    for start in range(0, len(base), chunk):
        b = base[start : start + chunk]
        sims = q @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T
        take = min(k, sims.shape[1])
        part = np.argpartition(-sims, take - 1, axis=1)[:, :take]
        sims = np.concatenate([best_sim, np.take_along_axis(sims, part, axis=1)], axis=1)
        cand = np.concatenate([best_ids, ids[start : start + chunk][part]], axis=1)
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        best_sim = np.take_along_axis(sims, order, axis=1)
        best_ids = np.take_along_axis(cand, order, axis=1)
    return best_ids


def append_row(name, row):
    """Append one result row to data/<name>.csv, writing the header on first use."""
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.csv"
    row = {"ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **row}
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)
