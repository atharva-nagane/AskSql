import json
from pathlib import Path

root = Path("data/spider")

for name in ["train_spider", "train_others", "dev"]:
    rows = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    dbs = {r["db_id"] for r in rows}
    print(name, "questions:", len(rows), "databases:", len(dbs))

print(rows[0]["question"])
print(rows[0]["query"])