from datetime import date

from pharmarag.quota import DailyCounter, answer_key


def test_daily_counter_limits_and_resets():
    days = [date(2026, 12, 14)]
    c = DailyCounter(2, today=lambda: days[0])
    assert c.use() and c.use() and not c.use()
    assert c.remaining() == 0
    days[0] = date(2026, 12, 15)  # next day
    assert c.remaining() == 2 and c.use()


def test_answer_key_normalizes_question():
    assert answer_key("  Is Lisinopril  SAFE? ", "rerank", 5, "m") == \
        answer_key("is lisinopril safe?", "rerank", 5, "m")
    assert answer_key("q", "rerank", 5, "m") != answer_key("q", "dense", 5, "m")
