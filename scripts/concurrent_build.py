"""Build the default HNSW index with CREATE INDEX CONCURRENTLY while a writer inserts rows.

The writer inserts copies of existing vectors under tenant_id 9 (a tenant no query uses), one row at
a time, and records each insert's latency. After the build the script deletes those rows and runs
VACUUM, so the data set is the same as before. It refuses to start if tenant 9 already has rows.
"""

import argparse
import subprocess
import sys
import threading
import time

import numpy as np

from common import WORK, append_row, connect, percentile_ms
from safety import require_destructive_ok

FIRST_ID = 2_000_000


def writer(stop, lat, errors):
    base = np.load(WORK / "base.npy", mmap_mode="r", allow_pickle=False)
    with connect() as conn:
        next_id = FIRST_ID
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                conn.execute("INSERT INTO items (id, tenant_id, embedding) VALUES (%s, 9, %s)",
                             (next_id, np.asarray(base[next_id % len(base)])))
                lat.append(time.perf_counter() - t0)
            except Exception as e:
                errors.append(str(e))
            next_id += 1
            time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mwm", default="8GB")
    ap.add_argument("--workers", default="2")
    a = ap.parse_args()
    with connect() as conn:
        require_destructive_ok(conn, "insert and then delete benchmark rows in items")
        if conn.execute("SELECT count(*) FROM items WHERE tenant_id = 9").fetchone()[0]:
            raise SystemExit("tenant_id 9 already has rows; this script uses tenant 9 for its own rows")

    stop, lat, errors = threading.Event(), [], []
    th = threading.Thread(target=writer, args=(stop, lat, errors), daemon=True)
    th.start()
    time.sleep(10)
    before = len(lat)
    t0 = time.monotonic()
    subprocess.run([sys.executable, "scripts/build_index.py", "--concurrently", "--mwm", a.mwm,
                    "--workers", a.workers, "--label", "concurrently_with_writes"], check=True)
    build_s = time.monotonic() - t0
    during = lat[before:]
    stop.set()
    th.join()
    append_row("concurrent_writes", {
        "build_s_incl_start": round(build_s, 1),
        "inserts_during_build": len(during),
        "insert_errors": len(errors),
        "insert_p50_ms": round(percentile_ms(during, 50), 2) if during else "",
        "insert_p99_ms": round(percentile_ms(during, 99), 2) if during else "",
        "insert_max_ms": round(max(during) * 1000, 2) if during else "",
        "first_error": errors[0] if errors else "",
    })
    with connect() as conn:
        conn.execute("DELETE FROM items WHERE tenant_id = 9 AND id >= %s", (FIRST_ID,))
        conn.execute("VACUUM ANALYZE items")


if __name__ == "__main__":
    main()
