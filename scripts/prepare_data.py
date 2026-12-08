"""Download the dataset, hold out the query vectors, assign tenants, and compute the exact ground truth.

Dataset: KShivendu/dbpedia-entities-openai-1M on Hugging Face (1,000,000 DBpedia entities embedded
with OpenAI text-embedding-ada-002, 1,536 dimensions).

Writes to work/:
  base.npy      (999,000 x 1,536 float32)  the rows loaded into Postgres; row i gets id i + 1
  tenant.npy    (999,000 int16)            tenant_id per row: 1 = ~50%, 2 = ~5%, 3 = ~0.5%, 4 = the rest
  queries.npy   (1,000 x 1,536 float32)    held-out query vectors, never loaded
  gt_all.npy    (1,000 x 100 int64)        exact top 100 ids per query by cosine distance
  gt_t1/2/3.npy (1,000 x 100 int64)        exact top 100 ids per query inside tenant 1, 2 and 3
"""

import argparse
import json

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from common import DIM, WORK, top_k_cosine

REPO = "KShivendu/dbpedia-entities-openai-1M"
# The dataset commit used on 7 December 2026 (last changed 2025-10-19), so the files cannot change under us.
REVISION = "af9b8869cc2d8debbd254d77737865bb09a2067f"
SEED = 20261207
N_QUERIES = 1000
TENANT_SHARES = {3: 0.005, 2: 0.05, 1: 0.50}  # the rest is tenant 4


def load_vectors(path):
    files = sorted(path.rglob("*.parquet"))
    chunks = []
    for f in files:
        col = pq.read_table(f, columns=["openai"]).column("openai").combine_chunks()
        flat = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
        chunks.append(flat.reshape(-1, DIM))
    return files, np.concatenate(chunks)


def assign_tenants(n, rng):
    u = rng.random(n)
    tenant = np.full(n, 4, dtype=np.int16)
    edge = 0.0
    for t in (3, 2, 1):
        tenant[(u >= edge) & (u < edge + TENANT_SHARES[t])] = t
        edge += TENANT_SHARES[t]
    return tenant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=100)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=WORK / "hf", allow_patterns=["*.parquet"])
    files, vectors = load_vectors(WORK / "hf")
    print(f"{len(files)} parquet files, vectors {vectors.shape}", flush=True)

    rng = np.random.default_rng(SEED)
    held_out = np.sort(rng.choice(len(vectors), N_QUERIES, replace=False))
    keep = np.ones(len(vectors), dtype=bool)
    keep[held_out] = False
    queries, base = vectors[held_out], vectors[keep]
    del vectors
    tenant = assign_tenants(len(base), rng)
    ids = np.arange(1, len(base) + 1, dtype=np.int64)

    np.save(WORK / "base.npy", base)
    np.save(WORK / "queries.npy", queries)
    np.save(WORK / "tenant.npy", tenant)

    norms = np.linalg.norm(base, axis=1)
    info = {
        "dataset": REPO,
        "revision": REVISION,
        "seed": SEED,
        "rows_loaded": int(len(base)),
        "queries": int(len(queries)),
        "held_out_source_rows": held_out.tolist()[:5] + ["..."],
        "tenant_rows": {int(t): int((tenant == t).sum()) for t in (1, 2, 3, 4)},
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }

    np.save(WORK / "gt_all.npy", top_k_cosine(queries, base, ids, args.k))
    for t in (1, 2, 3):
        mask = tenant == t
        np.save(WORK / f"gt_t{t}.npy", top_k_cosine(queries, base[mask], ids[mask], args.k))
    (WORK / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
