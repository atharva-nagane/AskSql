from evaluate import is_correct, run_sql


def test_wrong_answer_is_not_correct():
    gold_sql = "SELECT count(*) FROM singer"
    gold = run_sql("concert_singer", gold_sql)
    wrong = run_sql("concert_singer", "SELECT count(*) FROM stadium WHERE 1=0")
    assert not is_correct(wrong, gold, gold_sql)


def test_writes_are_blocked():
    assert run_sql("concert_singer", "DELETE FROM singer") is None