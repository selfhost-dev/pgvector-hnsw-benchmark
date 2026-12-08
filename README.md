# pgvector HNSW benchmark

The scripts, settings and raw results behind the Selfhost.dev post
**"pgvector HNSW Index: How to Tune ef_search, m and ef_construction, Measured"**
(link: `<post-url>`).

Tested on 7 December 2026 with PostgreSQL 19.0 and pgvector 0.8.7 on AWS ap-south-1 (Mumbai).

## What was measured

- Recall@10 and latency for `hnsw.ef_search` from 10 to 400, at 1 and 8 clients
- Filtered queries (`WHERE tenant_id = ...`) at 50%, 5% and 0.5% of rows, with `hnsw.iterative_scan`
  off, `relaxed_order` and `strict_order`, a partial index, and exact search
- Build time, index size and recall for `m` 8 / 16 / 32 x `ef_construction` 64 / 128 / 200
- Build time with too little `maintenance_work_mem`, with 0 / 2 / 4 parallel workers, and with
  `CREATE INDEX CONCURRENTLY` while rows are being inserted
- `halfvec` against `vector`, and IVFFlat against HNSW, on the same data
- The same queries on a machine with half the memory

## Setup

| Part | What we used |
|---|---|
| Database | Selfhost.dev managed PostgreSQL 19.0, pgvector 0.8.7, m7g.xlarge (4 vCPU, 16 GB, arm64), 150 GB gp3, ap-south-1b. Server settings as delivered: `shared_buffers` 4 GB, `maintenance_work_mem` 512 MB, `work_mem` 64 MB, `max_parallel_maintenance_workers` 2. The second machine: m7g.large (2 vCPU, 8 GB) |
| Client | c7g.2xlarge (8 vCPU, 16 GB), Ubuntu 24.04, ap-south-1a, Python 3.12 with psycopg 3 |
| Data | [KShivendu/dbpedia-entities-openai-1M](https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M): 1,000,000 OpenAI `text-embedding-ada-002` vectors, 1,536 dimensions. 1,000 held out as queries (seed 20261207), 999,000 loaded |
| Tenants | `tenant_id` with a fixed seed: 1 = 499,727 rows (50.0%), 2 = 50,107 (5.0%), 3 = 5,056 (0.51%), 4 = the rest |
| Ground truth | Exact top 100 per query by cosine distance, computed with numpy over all rows and over each tenant (`scripts/prepare_data.py`) |
| Distance | Cosine (`vector_cosine_ops`, `<=>`) |

## Layout

```
scripts/   data preparation, load, index builds, the benchmark, the CONCURRENTLY test, run_all.sh
sql/       the check queries and the ef_search settings demo
data/      raw_numbers.csv (every benchmark run), builds.csv (every index build), load.csv,
           concurrent_writes.csv, dataset_info.json
results/   the logs of each phase and the settings demo output; results/plans/ has one EXPLAIN
           (ANALYZE, BUFFERS) plan per setting, with the query vector shortened
tests/     tests for the recall, percentile and exact top-k helpers
```

## Running it

On the client:

```sh
uv sync --locked                          # installs the exact, hash-checked versions in uv.lock
uv run pytest
uv run python scripts/prepare_data.py     # downloads ~9 GB, writes work/ (about 7 GB)
export PGHOST=<host> PGUSER=<user> PGDATABASE=<benchmark database> PGSSLMODE=require   # password in ~/.pgpass
export BENCH_ALLOW_DESTRUCTIVE=1          # only after checking PG* points at a benchmark database
MWM=7500MB WORKERS=2 scripts/run_all.sh load small_mwm workers default cold filters concurrently grid halfvec ivfflat
```

`cold` must run right after a database restart. `small_instance` runs after the database is
resized to the smaller machine.

**Use a database nobody else uses.** The scripts drop and recreate the `items` table, drop and create
the indexes `items_ann` and `items_ann_partial`, and insert and delete rows. Each script prints the
database, user and server it is connected to, and refuses to drop or delete anything unless
`BENCH_ALLOW_DESTRUCTIVE=1` is set. `sql/ef_search_settings.sql` changes database and role settings
only inside a transaction that it rolls back.

**TLS was off on the test day.** The test database had TLS turned off, and the client connected
with `sslmode=prefer`, which falls back to plain text without telling you. Do not copy that: use
`sslmode=require`, or `verify-full` with `PGSSLROOTCERT`, for anything that crosses a network you
don't control.

## How each number was taken

- **Recall@10**: the share of the exact top 10 found in the first 10 rows returned, averaged over
  the 1,000 queries; missing rows count as misses.
- **Latency**: client-side time for one query, including the network round trip between two
  availability zones. p50 / p95 / p99 over 1,000 queries (8,000 with 8 clients).
- **Warm runs**: one unmeasured pass of all queries before each measured pass. The cold row is the
  first pass after a database restart.
- **8 clients**: 8 threads, each running all 1,000 queries from a different starting point.
- **Plans**: every query is planned with its own values (`plan_cache_mode = force_custom_plan`),
  and `plan_index` in `raw_numbers.csv` names the index the plan used for the first query.
  The first run of `filter_t3_ef100` did not force this; its plan column is not reliable, and
  `filter_t3_ef100_custom` is the rerun.
- **Index size**: `pg_relation_size` of the index.

## Notes on the results

- **Build memory.** Parallel builds with `maintenance_work_mem = 8GB` failed with
  `could not resize shared memory segment ... No space left on device` (the graph lives in
  `/dev/shm`). 7,800 MB worked in a probe, so every build after `small_mwm` used `MWM=7500MB`.
  The serial build (`workers_0`) ran at 8 GB. The rows for the failed builds stay in `builds.csv`.
- **Grid latency is not comparable.** Each grid configuration was measured right after its own
  build, when the operating system cache held other pages. The grid row for `m = 16,
  ef_construction = 64` at `ef_search = 100` has a p95 of 48.8 ms, against 7.5 ms for the same
  settings in `ef_sweep`, with about the same number of index blocks read. Use the grid for recall
  and build time. The IVFFlat rows were also measured right after their build.
- **Filtered plans.** At `ef_search = 100` the planner chose the `tenant_id` btree and an exact
  sort for tenant 3 (`filter_t3_ef100_custom`); at `ef_search = 40` it chose HNSW.
- **Resize.** The `small_instance` rows ran on m7g.large after a resize through the Selfhost.dev
  API. The resize was a switchover to a new node, and the server settings did not change:
  `shared_buffers` stayed 4 GB and `effective_cache_size` 12 GB on the 8 GB machine.
- **Recall at 8 clients** is not computed again: the rows are the same queries as the 1-client run
  with the same settings, so `recall_at_10` is empty for them.
- **Changes after the run.** The scripts were hardened after the 7 December 2026 run, without
  changing what they measure: SQL is built with `psycopg.sql`, `build_index.py --where` became
  `--partial-tenant`, destructive steps need `BENCH_ALLOW_DESTRUCTIVE=1`, and the settings demo
  rolls back its `ALTER DATABASE` / `ALTER ROLE` step. `results/ef_search_settings.log` is the output
  of the earlier version, which applied and then reset those settings.

## Dependencies

`uv.lock` pins every package with its hash, all from PyPI. `huggingface-hub` 2.x downloads through
`httpx2` and `httpcore2` (from the [pydantic/httpx2](https://github.com/pydantic/httpx2) project) and
`hf-xet` (from [huggingface/xet-core](https://github.com/huggingface/xet-core)); `httpx2-jsfetch` is
only installed on emscripten. The dataset is pinned to the commit used on the test day
(`af9b8869cc2d8debbd254d77737865bb09a2067f`).
