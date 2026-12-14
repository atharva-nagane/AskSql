import sqlite3
import time
from pathlib import Path

import sqlglot
from sqlglot import exp


def check_sql(sql):
    """Allow exactly one read-only query. Raise ValueError otherwise."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError as e:
        raise ValueError("Could not parse the SQL") from e
    if len(statements) != 1:
        raise ValueError("Only one statement is allowed")
    if not isinstance(statements[0], exp.Query):
        raise ValueError("Only SELECT queries are allowed")


def safe_execute(db_path, sql, timeout=5.0, max_rows=100):
    check_sql(sql)
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)  # second layer: read-only
    con.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description]
        return columns, cur.fetchmany(max_rows)
    finally:
        con.close()