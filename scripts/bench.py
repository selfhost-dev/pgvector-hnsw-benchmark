"""Run the 1,000 held-out queries against items and record recall@10, latency and throughput.

One row per (setting value, client count) goes to data/raw_numbers.csv. Recall comes from the
single-client run; with more clients each one runs every query, starting at a different offset.

Examples:
  bench.py --label default --ef 10,20,40,64,100,200,400 --clients 1,8
  bench.py --label filter --tenant 3 --ef 40 --iterative off,relaxed_order,strict_order
  bench.py --label limit50 --ef 40 --limit 50
  bench.py --label halfvec --halfvec --ef 40,100
  bench.py --label ivfflat --probes 1,10,40
  bench.py --label cold --ef 40 --no-warmup --clients 1   # first pass after a restart
"""

import argparse
import re
import threading
import time

import numpy as np

from common import DIM, RESULTS, WORK, append_row, connect, percentile_ms, recall_at_k
from safety import safe_label, set_statement


def query_sql(a):
    where = "WHERE tenant_id = %(t)s " if a.tenant else ""
    if a.halfvec:
        order = f"embedding::halfvec({DIM}) <=> %(q)s::halfvec({DIM})"
    else:
        order = "embedding <=> %(q)s"
    return f"SELECT id FROM items {where}ORDER BY {order} LIMIT {int(a.limit)}"


def apply_settings(conn, gucs):
    # The driver prepares every statement; after five runs PostgreSQL may switch to a generic plan
    # that ignores the tenant value and differs from EXPLAIN. Plan each query with its own values.
    conn.execute("SET plan_cache_mode = force_custom_plan")
    for k, v in gucs.items():
        conn.execute(set_statement(k, v))


def run_pass(gucs, a, queries, order):
    """Run the queries in the given order on one connection; return ids per query and seconds per query."""
    sql = query_sql(a)
    ids, secs = {}, {}
    with connect() as conn:
        apply_settings(conn, gucs)
        for i in order:
            t0 = time.perf_counter()
            rows = conn.execute(sql, {"q": queries[i], "t": a.tenant}).fetchall()
            secs[i] = time.perf_counter() - t0
            ids[i] = [r[0] for r in rows]
    return ids, secs


def plan_of(gucs, a, query):
    with connect() as conn:
        apply_settings(conn, gucs)
        plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + query_sql(a), {"q": query, "t": a.tenant}).fetchall()
    return "\n".join(r[0] for r in plan)


def plan_index(plan):
    """Name of the index the plan scans, or 'none' for an exact scan without one."""
    m = re.search(r"Index Scan using (\S+) on items", plan)
    return m.group(1) if m else "none"


def index_io(conn):
    return conn.execute(
        "SELECT coalesce(sum(idx_blks_read), 0), coalesce(sum(idx_blks_hit), 0) FROM pg_statio_user_indexes "
        "WHERE relname = 'items' AND indexrelname LIKE 'items_ann%%'"
    ).fetchone()


def measure(gucs, a, queries, truth, clients, label_extra):
    n = len(queries)
    with connect() as conn:
        io0 = index_io(conn)
    if clients == 1:
        t0 = time.perf_counter()
        ids, secs = run_pass(gucs, a, queries, range(n))
        wall = time.perf_counter() - t0
        lat = list(secs.values())
        recall = float(np.mean([recall_at_k(ids[i], truth[i], 10) for i in range(n)]))
        rows = [len(ids[i]) for i in range(n)]
    else:
        results, threads = [None] * clients, []
        for c in range(clients):
            order = [(c * n // clients + j) % n for j in range(n)]
            th = threading.Thread(target=lambda c=c, o=order: results.__setitem__(c, run_pass(gucs, a, queries, o)))
            threads.append(th)
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.perf_counter() - t0
        lat = [s for _, secs in results for s in secs.values()]
        recall, rows = None, [len(v) for ids, _ in results for v in ids.values()]
    with connect() as conn:
        io1 = index_io(conn)
    append_row("raw_numbers", {
        "label": a.label,
        **label_extra,
        "tenant": a.tenant or "",
        "limit": a.limit,
        "clients": clients,
        "queries_run": len(lat),
        "recall_at_10": "" if recall is None else round(recall, 4),
        "rows_avg": round(float(np.mean(rows)), 2),
        "rows_min": int(np.min(rows)),
        "p50_ms": round(percentile_ms(lat, 50), 2),
        "p95_ms": round(percentile_ms(lat, 95), 2),
        "p99_ms": round(percentile_ms(lat, 99), 2),
        "qps": round(len(lat) / wall, 1),
        "idx_blks_read": int(io1[0] - io0[0]),
        "idx_blks_hit": int(io1[1] - io0[1]),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ef", default="", help="comma list of hnsw.ef_search values")
    ap.add_argument("--probes", default="", help="comma list of ivfflat.probes values")
    ap.add_argument("--iterative", default="", help="comma list of hnsw.iterative_scan values")
    ap.add_argument("--set", action="append", default=[], help="extra setting, name=value")
    ap.add_argument("--tenant", type=int, default=0)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--clients", default="1")
    ap.add_argument("--halfvec", action="store_true")
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--expect-no-index", action="store_true", help="exact search: the plan must not use items_ann")
    ap.add_argument("--no-warmup", action="store_true", help="measure the first pass (cold numbers)")
    a = ap.parse_args()

    queries = np.load(WORK / "queries.npy", allow_pickle=False)[: a.queries]
    truth = np.load(WORK / (f"gt_t{a.tenant}.npy" if a.tenant else "gt_all.npy"), allow_pickle=False)[: a.queries]
    extra = dict(s.split("=", 1) for s in a.set)

    combos = []
    for ef in [x for x in a.ef.split(",") if x] or [None]:
        for it in [x for x in a.iterative.split(",") if x] or [None]:
            for pr in [x for x in a.probes.split(",") if x] or [None]:
                g = dict(extra)
                if ef:
                    g["hnsw.ef_search"] = ef
                if it:
                    g["hnsw.iterative_scan"] = it
                if pr:
                    g["ivfflat.probes"] = pr
                combos.append(g)

    for i, gucs in enumerate(combos):
        settings = ";".join(f"{k}={v}" for k, v in gucs.items())
        plan = plan_of(gucs, a, queries[0])
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"plan_{safe_label(a.label)}_{i}.txt").write_text(f"-- {settings}\n{plan}")
        used = plan_index(plan)
        print(f"plan index: {used}", flush=True)
        if a.expect_no_index and used.startswith("items_ann"):
            raise SystemExit(f"plan uses {used}; expected no ANN index")
        if not a.no_warmup:
            run_pass(gucs, a, queries, range(len(queries)))
        for c in [int(x) for x in a.clients.split(",")]:
            measure(gucs, a, queries, truth, c, {"settings": settings, "plan_index": used})


if __name__ == "__main__":
    main()
