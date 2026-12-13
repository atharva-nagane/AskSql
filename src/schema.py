import sqlite3
from pathlib import Path

DB_ROOT = Path("data/spider/database")


def get_schema(db_id):
    path = (DB_ROOT / db_id / f"{db_id}.sqlite").resolve()
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)  # read-only
    rows = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' "
        "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    con.close()
    return "\n\n".join(r[0] for r in rows)


if __name__ == "__main__":
    print(get_schema("concert_singer"))