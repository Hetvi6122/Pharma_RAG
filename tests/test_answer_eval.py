import pytest

from pharmarag.answer import NOT_FOUND
from pharmarag.answer_eval import judge, run, summarize, with_retry
from pharmarag.search import Searcher

CHUNKS = [
    {"drug": "Glucophage", "generic_name": "METFORMIN", "section": "Adverse Reactions",
     "text": "diarrhea nausea vomiting metformin side effects", "chunk_id": "m:ar:0"},
    {"drug": "Zestril", "generic_name": "LISINOPRIL", "section": "Indications and Usage",
     "text": "lisinopril treats hypertension", "chunk_id": "l:i:0"},
]
Q = {"id": "q1", "generic": "metformin", "question": "metformin side effects",
     "sections": ["Adverse Reactions"]}


def test_judge_scores_relevance_and_precision():
    result = {"found": True, "warnings": [],
              "sources": [{"n": 1}, {"n": 2}]}  # cites one relevant, one not
    r = judge(Q, CHUNKS, result)
    assert r["answered"] and r["valid_citations"] and r["cites_relevant"]
    assert r["precision"] == pytest.approx(0.5) and r["retrieval_hit"]


def test_run_and_summarize_with_fake_llm(tmp_path):
    searcher = Searcher(CHUNKS, use_dense=False)
    cache = tmp_path / "cache.jsonl"
    calls = []

    def fake(system, prompt):
        calls.append(prompt)
        return NOT_FOUND if "stock price" in prompt else "Diarrhea is common [1]."

    rows_a = run(searcher, [Q], fake, mode="bm25", pause=0, cache=cache)
    rows_u = run(searcher, [{"id": "u1", "question": "metformin stock price"}], fake,
                 mode="bm25", pause=0, cache=cache)
    s = summarize(rows_a, rows_u)
    assert s["answer_rate"] == 1.0 and s["cites_relevant_rate"] == 1.0
    assert s["refusal_rate"] == 1.0
    # cached: running again makes no new LLM calls
    run(searcher, [Q], fake, mode="bm25", pause=0, cache=cache)
    assert len(calls) == 2


def test_with_retry_retries_rate_limits_only():
    attempts = []

    def flaky(system, prompt):
        attempts.append(1)
        if len(attempts) < 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert with_retry(flaky, wait=0)("s", "p") == "ok" and len(attempts) == 2

    def broken(system, prompt):
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        with_retry(broken, wait=0)("s", "p")


def test_with_retry_does_not_wait_on_daily_quota():
    attempts = []

    def exhausted(system, prompt):
        attempts.append(1)
        raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")

    with pytest.raises(RuntimeError):
        with_retry(exhausted, wait=0)("s", "p")
    assert len(attempts) == 1
