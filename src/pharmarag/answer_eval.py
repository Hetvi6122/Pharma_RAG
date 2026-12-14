"""Answer-quality evaluation for `pharmarag ask`.

Answerable questions (eval/questions.jsonl), per answer:
- answered:        the model gave an answer instead of NOT_IN_LABELS
- valid_citations: has at least one citation and none point to a missing source
- cites_relevant:  at least one cited chunk is from the right drug AND right section
- precision:       share of cited chunks that are relevant (low = over-citing)
Unanswerable questions (eval/unanswerable.jsonl): refusal rate.

Limit: relevance is section-level, so this checks the answer is grounded in
the right part of the right label, not that every sentence is medically correct.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from pharmarag.answer import answer
from pharmarag.evaluate import is_relevant


def with_retry(generate: Callable[[str, str], str], tries: int = 4, wait: float = 20.0):
    """Retry on rate-limit or server errors (free tiers allow few requests per minute)."""

    def wrapped(system: str, prompt: str) -> str:
        for attempt in range(tries):
            try:
                return generate(system, prompt)
            except Exception as e:  # SDK raises different classes per error
                msg = str(e)
                daily = "PerDay" in msg or "per day" in msg  # waiting won't help; quota resets daily
                if attempt == tries - 1 or daily or not any(c in msg for c in ("429", "500", "503")):
                    raise
                time.sleep(wait * (attempt + 1))
        raise RuntimeError("unreachable")

    return wrapped


def judge(q: dict, top: list[dict], result: dict) -> dict:
    cited = [top[s["n"] - 1] for s in result["sources"]]
    relevant = [c for c in cited if is_relevant(c, q)] if "generic" in q else []
    return {
        "id": q["id"],
        "answered": result["found"],
        "n_citations": len(cited),
        "valid_citations": result["found"] and bool(cited) and not result["warnings"],
        "cites_relevant": bool(relevant),
        "precision": len(relevant) / len(cited) if cited else 0.0,
        "retrieval_hit": any(is_relevant(c, q) for c in top) if "generic" in q else None,
    }


def run(searcher, questions, generate, k=5, mode="dense", pause=4.0, cache: Path | None = None):
    """Answer each question once. Cached rows are reused, so a crash can resume."""
    done = {}
    if cache and cache.exists():
        done = {r["id"]: r for r in map(json.loads, cache.read_text().splitlines()) if r}
    rows = []
    for q in questions:
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        top = [searcher.chunks[i] for i, _ in searcher.search(q["question"], mode, k)]
        result = answer(q["question"], top, generate)
        row = {**judge(q, top, result), "answer": result["answer"]}
        rows.append(row)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("a") as f:
                f.write(json.dumps(row) + "\n")
        time.sleep(pause)
    return rows


def summarize(answerable: list[dict], unanswerable: list[dict]) -> dict:
    def rate(rows, key):
        return sum(bool(r[key]) for r in rows) / len(rows) if rows else 0.0

    answered = [r for r in answerable if r["answered"]]
    hits = [r for r in answerable if r["retrieval_hit"]]
    return {
        "n_answerable": len(answerable),
        "answer_rate": rate(answerable, "answered"),
        "valid_citation_rate": rate(answered, "valid_citations"),
        "cites_relevant_rate": rate(answerable, "cites_relevant"),
        "cites_relevant_when_retrieval_hit": rate(hits, "cites_relevant"),
        "citation_precision": (sum(r["precision"] for r in answered) / len(answered)
                               if answered else 0.0),
        "avg_citations": (sum(r["n_citations"] for r in answered) / len(answered)
                          if answered else 0.0),
        "n_unanswerable": len(unanswerable),
        "refusal_rate": 1 - rate(unanswerable, "answered") if unanswerable else 0.0,
    }


def to_markdown(s: dict, model: str, mode: str = "dense") -> str:
    return "\n".join([
        f"Model: {model}. Retrieval: {mode} top-5.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer rate (answerable Qs, n={s['n_answerable']}) | {s['answer_rate']:.3f} |",
        f"| Valid citations (of answered) | {s['valid_citation_rate']:.3f} |",
        f"| Cites a relevant label section | {s['cites_relevant_rate']:.3f} |",
        f"| ... when retrieval found one | {s['cites_relevant_when_retrieval_hit']:.3f} |",
        f"| Citation precision | {s['citation_precision']:.3f} |",
        f"| Avg citations per answer | {s['avg_citations']:.2f} |",
        f"| Refusal rate (unanswerable Qs, n={s['n_unanswerable']}) | {s['refusal_rate']:.3f} |",
    ])
