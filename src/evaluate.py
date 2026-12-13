import sqlite3
import time
from collections import Counter

from schema import DB_ROOT
from splits import load, train_val_split


def run_sql(db_id, sql, timeout=5.0):
    """Return the result rows, or None if the query fails or runs too long."""
    path = (DB_ROOT / db_id / f"{db_id}.sqlite").resolve()
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
    try:
        return con.execute(sql).fetchall()
    except (sqlite3.Error, sqlite3.Warning):
        return None
    finally:
        con.close()


def is_correct(pred_rows, gold_rows, gold_sql):
    if pred_rows is None:
        return False
    if "order by" in gold_sql.lower():  # row order matters
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


def evaluate(rows, preds):
    correct = valid = total = skipped = 0
    for row, pred in zip(rows, preds, strict=True):
        gold = run_sql(row["db_id"], row["query"], timeout=30)
        if gold is None:  # broken answer in the dataset itself
            skipped += 1
            continue
        result = run_sql(row["db_id"], pred)
        total += 1
        valid += result is not None
        correct += is_correct(result, gold, row["query"])
    return {
        "total": total,
        "skipped": skipped,
        "accuracy": round(100 * correct / total, 2),
        "valid_sql": round(100 * valid / total, 2),
    }


if __name__ == "__main__":
    # Sanity check: the gold queries scored against themselves must give 100
    for name, rows in [("val", train_val_split()[1]), ("dev", load("dev"))]:
        print(name, evaluate(rows, [r["query"] for r in rows]))