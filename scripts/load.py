"""Create the items table and load work/base.npy with binary COPY. The primary key is added after the load.

The script drops any existing items table first, so it needs BENCH_ALLOW_DESTRUCTIVE=1.
"""

import time

import numpy as np

from common import DIM, WORK, append_row, connect
from safety import require_destructive_ok


def main():
    base = np.load(WORK / "base.npy", mmap_mode="r", allow_pickle=False)
    tenant = np.load(WORK / "tenant.npy", allow_pickle=False)
    with connect() as conn:
        require_destructive_ok(conn, "drop and recreate the items table")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with connect() as conn:  # reconnect so the vector type is registered
        conn.execute("DROP TABLE IF EXISTS items")
        conn.execute(f"CREATE TABLE items (id integer NOT NULL, tenant_id smallint NOT NULL, embedding vector({DIM}) NOT NULL)")
        t0 = time.monotonic()
        with conn.cursor() as cur, cur.copy("COPY items (id, tenant_id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "int2", "vector"])
            for i in range(len(base)):
                copy.write_row((i + 1, int(tenant[i]), np.asarray(base[i])))
                if (i + 1) % 100_000 == 0:
                    print(f"{i + 1} rows, {time.monotonic() - t0:.0f} s", flush=True)
        copy_s = time.monotonic() - t0
        t1 = time.monotonic()
        conn.execute("ALTER TABLE items ADD PRIMARY KEY (id)")
        conn.execute("CREATE INDEX items_tenant_id ON items (tenant_id)")
        conn.execute("VACUUM ANALYZE items")
        rows = conn.execute("SELECT count(*), pg_total_relation_size('items'), pg_relation_size('items') FROM items").fetchone()
        append_row("load", {
            "rows": rows[0],
            "copy_s": round(copy_s, 1),
            "pk_index_vacuum_s": round(time.monotonic() - t1, 1),
            "table_bytes": rows[2],
            "total_bytes": rows[1],
        })


if __name__ == "__main__":
    main()
