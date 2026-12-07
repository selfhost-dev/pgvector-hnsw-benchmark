"""Build one ANN index on items, timing it and keeping every notice Postgres sends.

Every ANN index this script makes is named items_ann (or items_ann_partial with --where), and the
script drops ANN indexes on items first, so a benchmark always runs against exactly one of them.

Examples:
  build_index.py --m 16 --efc 64 --mwm 8GB --workers 2
  build_index.py --mwm 512MB --timeout-min 60            # the "graph no longer fits" run
  build_index.py --halfvec --m 16 --efc 64 --mwm 8GB
  build_index.py --ivfflat --lists 1000 --mwm 8GB
  build_index.py --where "tenant_id = 3" --keep-others   # a partial index next to the main one
"""

import argparse
import threading
import time

from common import DIM, append_row, connect

ANN_INDEXES = "SELECT indexrelid::regclass::text FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid " \
              "JOIN pg_am a ON a.oid = c.relam WHERE i.indrelid = 'items'::regclass AND a.amname IN ('hnsw', 'ivfflat')"


def index_sql(a, name):
    using = "ivfflat" if a.ivfflat else "hnsw"
    if a.halfvec:
        target, opclass = f"(embedding::halfvec({DIM}))", "halfvec_cosine_ops"
    else:
        target, opclass = "embedding", "vector_cosine_ops"
    opts = f"lists = {a.lists}" if a.ivfflat else f"m = {a.m}, ef_construction = {a.efc}"
    where = f" WHERE {a.where}" if a.where else ""
    conc = " CONCURRENTLY" if a.concurrently else ""
    return f"CREATE INDEX{conc} {name} ON items USING {using} ({target} {opclass}) WITH ({opts}){where}"


def watch_progress(stop, samples):
    """Sample pg_stat_progress_create_index every 30 s from a second connection."""
    with connect() as conn:
        while not stop.wait(30):
            row = conn.execute(
                "SELECT phase, tuples_done, tuples_total, blocks_done, blocks_total "
                "FROM pg_stat_progress_create_index WHERE relid = 'items'::regclass"
            ).fetchone()
            if row:
                samples.append((round(time.monotonic(), 1), *row))
                print("progress", row, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--efc", type=int, default=64)
    ap.add_argument("--mwm", default=None, help="maintenance_work_mem for this session; default keeps the server value")
    ap.add_argument("--workers", type=int, default=None, help="max_parallel_maintenance_workers for this session")
    ap.add_argument("--halfvec", action="store_true")
    ap.add_argument("--ivfflat", action="store_true")
    ap.add_argument("--lists", type=int, default=1000)
    ap.add_argument("--where", default=None)
    ap.add_argument("--concurrently", action="store_true")
    ap.add_argument("--keep-others", action="store_true", help="do not drop the other ANN indexes")
    ap.add_argument("--timeout-min", type=int, default=0, help="cancel the build after this many minutes")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    name = "items_ann_partial" if a.where else "items_ann"

    notices = []
    with connect() as conn:
        conn.add_notice_handler(lambda d: notices.append(
            " ".join(x for x in (f"{d.severity}: {d.message_primary}",
                                 d.message_detail and f"DETAIL: {d.message_detail}",
                                 d.message_hint and f"HINT: {d.message_hint}") if x)))
        for (idx,) in conn.execute(ANN_INDEXES).fetchall():
            if not a.keep_others or idx == name:
                conn.execute(f"DROP INDEX {idx}")
        if a.mwm:
            conn.execute(f"SET maintenance_work_mem = '{a.mwm}'")
        if a.workers is not None:
            conn.execute(f"SET max_parallel_maintenance_workers = {a.workers}")
        conn.execute(f"SET statement_timeout = '{a.timeout_min}min'")
        settings = dict(conn.execute(
            "SELECT name, current_setting(name) FROM pg_settings WHERE name IN "
            "('maintenance_work_mem', 'max_parallel_maintenance_workers', 'max_worker_processes', 'shared_buffers')"
        ).fetchall())
        sql = index_sql(a, name)
        print(sql, settings, flush=True)

        stop, samples = threading.Event(), []
        watcher = threading.Thread(target=watch_progress, args=(stop, samples), daemon=True)
        watcher.start()
        t0 = time.monotonic()
        outcome = "ok"
        try:
            conn.execute(sql)
        except Exception as e:  # a timeout or an out-of-memory error is a result, not a crash
            outcome = f"{type(e).__name__}: {str(e).strip()}"
        seconds = time.monotonic() - t0
        stop.set()
        watcher.join()

        size = None
        if outcome == "ok":
            conn.execute("ANALYZE items")
            size = conn.execute("SELECT pg_relation_size(%s::regclass)", (name,)).fetchone()[0]
        last = samples[-1] if samples else None
        append_row("builds", {
            "label": a.label,
            "sql": sql,
            "maintenance_work_mem": settings.get("maintenance_work_mem"),
            "parallel_workers_setting": settings.get("max_parallel_maintenance_workers"),
            "shared_buffers": settings.get("shared_buffers"),
            "outcome": outcome,
            "build_s": round(seconds, 1),
            "index_bytes": size,
            "last_progress": "" if not last else f"{last[1]} {last[2]}/{last[3]} tuples",
            "notices": " | ".join(notices),
        })
    if outcome != "ok":
        raise SystemExit(f"build failed: {outcome}")


if __name__ == "__main__":
    main()
