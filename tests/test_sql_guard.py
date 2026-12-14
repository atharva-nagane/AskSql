import sqlite3

import pytest

from sql_guard import check_sql, safe_execute


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE singer (name TEXT, age INT)")
    con.executemany("INSERT INTO singer VALUES (?, ?)", [("A", 20), ("B", 30)])
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize("sql", [
    "INSERT INTO singer VALUES ('C', 1)",
    "UPDATE singer SET age = 1",
    "DELETE FROM singer",
    "DROP TABLE singer",
    "SELECT 1; DROP TABLE singer",
    "SELECT 1; -- note\nDELETE FROM singer",
    "PRAGMA writable_schema = ON",
    "ATTACH DATABASE 'x.db' AS x",
    "WITH a AS (SELECT 1) DELETE FROM singer",
    "",
])
def test_rejects_unsafe_sql(sql):
    with pytest.raises(ValueError):
        check_sql(sql)


@pytest.mark.parametrize("sql", [
    "SELECT name FROM singer",
    "SELECT name FROM singer; ",
    "SELECT name FROM singer UNION SELECT name FROM singer",
    "WITH a AS (SELECT * FROM singer) SELECT count(*) FROM a",
    "SELECT 'DROP TABLE singer'",
])
def test_allows_queries(db, sql):
    _, rows = safe_execute(db, sql)
    assert rows


def test_row_limit(db):
    _, rows = safe_execute(db, "SELECT * FROM singer", max_rows=1)
    assert len(rows) == 1


def test_long_query_is_stopped(db):
    endless = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
               "SELECT count(*) FROM c")
    with pytest.raises(sqlite3.OperationalError):
        safe_execute(db, endless, timeout=0.5)