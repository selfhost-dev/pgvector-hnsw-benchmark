#!/usr/bin/env bash
# The order the runs were made in. Each phase can be run on its own: scripts/run_all.sh <phase>
# Needs PGHOST/PGUSER/PGDATABASE in the environment and the password in ~/.pgpass.
# MWM is the maintenance_work_mem used for every build after the "too small" run.
# The phases drop and create the items table and its indexes, so they need BENCH_ALLOW_DESTRUCTIVE=1.
# PY, MWM, WORKERS and WORKER_LIST are trusted operator input: never fill them from untrusted sources.
set -euo pipefail
: "${BENCH_ALLOW_DESTRUCTIVE:?set BENCH_ALLOW_DESTRUCTIVE=1 to confirm PG* points at a database used only for this benchmark}"
export BENCH_ALLOW_DESTRUCTIVE
cd "$(dirname "$0")/.."
PY="${PY:-uv run --quiet python}"
MWM="${MWM:-8GB}"
WORKERS="${WORKERS:-2}"
log() { mkdir -p results; tee -a "results/$1.log"; }

phase_load() {
  $PY scripts/load.py 2>&1 | log load
}

# The default build at the server's own maintenance_work_mem (512 MB), stopped after 60 minutes.
phase_small_mwm() {
  $PY scripts/build_index.py --label default_mwm --timeout-min 60 2>&1 | log small_mwm
}

# Default parameters at a large maintenance_work_mem, with 0, 2 and 4 parallel workers.
phase_workers() {
  for w in ${WORKER_LIST:-0 2 4}; do
    $PY scripts/build_index.py --label "workers_$w" --mwm "$MWM" --workers "$w" 2>&1 | log workers || true
  done
}

# Everything that runs on the default index (m 16, ef_construction 64).
phase_default() {
  $PY scripts/build_index.py --label default --mwm "$MWM" --workers "$WORKERS" 2>&1 | log default
  $PY scripts/bench.py --label ef_sweep --ef 10,20,40,64,100,200,400 --clients 1,8 2>&1 | log default
  $PY scripts/bench.py --label limit50 --ef 40,100 --limit 50 2>&1 | log default
  psql -X -e -f sql/ef_search_settings.sql 2>&1 | log ef_search_settings
}

phase_filters() {
  for t in 1 2 3; do
    $PY scripts/bench.py --label "filter_t$t" --tenant "$t" --ef 40 --iterative off,relaxed_order,strict_order 2>&1 | log filters
  done
  phase_filters_t3
}

phase_filters_t3() {
  $PY scripts/bench.py --label filter_t3_ef100 --tenant 3 --ef 100 --iterative off,relaxed_order,strict_order 2>&1 | log filters
  $PY scripts/bench.py --label filter_t3_max_scan --tenant 3 --ef 40 --iterative relaxed_order \
    --set hnsw.max_scan_tuples=100000 2>&1 | log filters
  # Exact search: no ANN index for the planner to use.
  $PY scripts/bench.py --label filter_t3_exact --tenant 3 --set enable_indexscan=off --expect-no-index 2>&1 | log filters
  # A partial HNSW index for the 0.5% tenant, next to the main one.
  $PY scripts/build_index.py --label partial_t3 --partial-tenant 3 --keep-others --mwm "$MWM" --workers "$WORKERS" 2>&1 | log filters
  $PY scripts/bench.py --label filter_t3_partial --tenant 3 --ef 40 2>&1 | log filters
  psql -X -c "DROP INDEX IF EXISTS items_ann_partial" 2>&1 | log filters
}

phase_concurrently() {
  $PY scripts/concurrent_build.py --mwm "$MWM" --workers "$WORKERS" 2>&1 | log concurrently
}

# m x ef_construction grid; recall and latency at ef_search 40 and 100.
phase_grid() {
  for m in 8 16 32; do
    for efc in 64 128 200; do
      $PY scripts/build_index.py --label "grid_m${m}_efc${efc}" --m "$m" --efc "$efc" --mwm "$MWM" --workers "$WORKERS" 2>&1 | log grid
      $PY scripts/bench.py --label "grid_m${m}_efc${efc}" --ef 40,100 2>&1 | log grid
    done
  done
}

phase_halfvec() {
  $PY scripts/build_index.py --label halfvec --halfvec --mwm "$MWM" --workers "$WORKERS" 2>&1 | log halfvec
  $PY scripts/bench.py --label halfvec --halfvec --ef 40,100 --clients 1,8 2>&1 | log halfvec
}

phase_ivfflat() {
  $PY scripts/build_index.py --label ivfflat --ivfflat --lists 1000 --mwm "$MWM" --workers "$WORKERS" 2>&1 | log ivfflat
  $PY scripts/bench.py --label ivfflat --probes 1,10,40 --clients 1,8 2>&1 | log ivfflat
}

# Run right after a restart of the database (reboot from the console or API), so the first pass is cold.
phase_cold() {
  $PY scripts/bench.py --label cold_after_restart --ef 40 --no-warmup 2>&1 | log cold
}

# Rerun of filter_t3_ef100 with every query planned with its own values (needs the default index).
# The first run let prepared statements switch to a generic plan, so its plan column was wrong.
phase_filters_recheck() {
  $PY scripts/bench.py --label filter_t3_ef100_custom --tenant 3 --ef 100 --iterative off,relaxed_order,strict_order 2>&1 | log filters
}

# Run after the instance is resized; the default index must exist.
phase_small_instance() {
  $PY scripts/bench.py --label small_instance_cold --ef 40 --no-warmup 2>&1 | log small_instance
  $PY scripts/bench.py --label small_instance --ef 40,100 --clients 1,8 2>&1 | log small_instance
}

for p in "$@"; do "phase_$p"; done
