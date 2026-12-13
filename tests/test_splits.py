from splits import load, train_val_split


def dbs(rows):
    return {r["db_id"] for r in rows}


def test_no_database_leakage():
    train, val = train_val_split()
    dev = load("dev")
    assert not dbs(train) & dbs(val)
    assert not dbs(train) & dbs(dev)
    assert not dbs(val) & dbs(dev)