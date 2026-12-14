"""Usage limits for the public demo, so visitors can't use up the free Gemini quota.

Two limits: questions per visitor session, and questions per day for the whole
app. Repeated questions are answered from a cache and don't count.
"""

from __future__ import annotations

from datetime import date


class DailyCounter:
    """Counts calls per calendar day; resets automatically when the date changes."""

    def __init__(self, limit: int, today=date.today):
        self.limit, self._today = limit, today
        self.day, self.count = today(), 0

    def _roll(self) -> None:
        if self._today() != self.day:
            self.day, self.count = self._today(), 0

    def remaining(self) -> int:
        self._roll()
        return max(self.limit - self.count, 0)

    def use(self) -> bool:
        """Record one call. Returns False (and records nothing) if the limit is reached."""
        if self.remaining() == 0:
            return False
        self.count += 1
        return True


def answer_key(question: str, mode: str, k: int, model: str) -> tuple:
    """Same question asked twice (ignoring case and spaces) hits the cache."""
    return (" ".join(question.lower().split()), mode, k, model)
