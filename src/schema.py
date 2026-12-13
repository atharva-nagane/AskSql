import sqlite3
from pathlib import Path

DB_ROOT = Path("data/spider/database")


def get_schema(db_id, sample_rows=0):
    path = (DB_ROOT / db_id / f"{db_id}.sqlite").resolve()
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)  # read-only
    con.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    tables = con.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' "
        "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    blocks = []
    for name, ddl in tables:
        if sample_rows:
            rows = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}').fetchall()
            lines = [" | ".join(str(v)[:30] for v in row) for row in rows]
            if lines:
                ddl += "\n/* Example rows:\n" + "\n".join(lines) + "\n*/"
        blocks.append(ddl)
    con.close()
    return "\n\n".join(blocks)


if __name__ == "__main__":
    print(get_schema("concert_singer"))