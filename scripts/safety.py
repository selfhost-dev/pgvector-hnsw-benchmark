"""Guards for the scripts: safe SET statements, checked inputs, and the opt-in for destructive steps."""

import os
import re

from psycopg import sql

_SETTING_NAME = re.compile(r"[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)?")
_MEMORY = re.compile(r"[0-9]+(kB|MB|GB|TB)?")

DESTRUCTIVE_ENV = "BENCH_ALLOW_DESTRUCTIVE"


def set_statement(name, value):
    """SET name = 'value', with the name checked and the value passed as a quoted literal."""
    if not _SETTING_NAME.fullmatch(name):
        raise ValueError(f"not a setting name: {name!r}")
    return sql.SQL("SET {} = {}").format(sql.SQL(name), sql.Literal(str(value)))


def memory_value(value):
    """A PostgreSQL memory size such as 7500MB or 8GB; anything else is refused."""
    if not _MEMORY.fullmatch(value):
        raise ValueError(f"not a memory size: {value!r}")
    return value


def safe_label(label):
    """A label that is safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", label)


def destructive_allowed(env=os.environ):
    return env.get(DESTRUCTIVE_ENV) == "1"


def require_destructive_ok(conn, action):
    """Print the target database, then stop unless BENCH_ALLOW_DESTRUCTIVE=1 is set."""
    db, user, addr = conn.execute("SELECT current_database(), current_user, inet_server_addr()").fetchone()
    print(f"target: database {db}, user {user}, server {addr or 'local socket'}", flush=True)
    if not destructive_allowed():
        raise SystemExit(f"refusing to {action}: set {DESTRUCTIVE_ENV}=1 to confirm this is a benchmark database")
