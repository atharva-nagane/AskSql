import json
import random
from pathlib import Path

ROOT = Path("data/spider")


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def train_val_split(val_fraction=0.1, seed=42):
    rows = load("train_spider") + load("train_others")
    dbs = sorted({r["db_id"] for r in rows})
    random.Random(seed).shuffle(dbs)
    val_dbs = set(dbs[: int(len(dbs) * val_fraction)])
    train = [r for r in rows if r["db_id"] not in val_dbs]
    val = [r for r in rows if r["db_id"] in val_dbs]
    return train, val


if __name__ == "__main__":
    train, val = train_val_split()
    print("train:", len(train), "val:", len(val))