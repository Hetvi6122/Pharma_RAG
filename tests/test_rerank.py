from pharmarag.rerank import rerank
from pharmarag.search import Searcher

CHUNKS = [
    {"drug": "A", "generic_name": "ALPHA", "section": "Warnings", "text": "liver damage risk"},
    {"drug": "B", "generic_name": "BETA", "section": "Adverse Reactions", "text": "nausea"},
    {"drug": "C", "generic_name": "GAMMA", "section": "Warnings", "text": "liver failure"},
]


def fake_scorer(query, texts):
    # Scores by how many query words appear, so "liver" chunks win.
    q = set(query.lower().split())
    return [float(len(q & set(t.lower().replace(":", " ").split()))) for t in texts]


def test_rerank_orders_by_score_and_cuts_to_k():
    texts = ["x liver", "y", "z liver damage"]
    out = rerank("liver damage", [0, 1, 2], texts, fake_scorer, k=2)
    assert [i for i, _ in out] == [2, 0]
    assert rerank("q", [], texts, fake_scorer) == []


def fake_encoder(texts):
    import numpy as np
    return np.array([[1.0, 0.0] if "liver" in t.lower() else [0.0, 1.0] for t in texts])


def test_searcher_rerank_modes_use_injected_reranker():
    s = Searcher(CHUNKS, use_dense=True, encoder=fake_encoder, reranker=fake_scorer)
    top = s.search("liver damage", mode="rerank", k=1)
    assert top[0][0] == 0  # both liver chunks retrieved; reranker prefers "liver damage"
    top = s.search("liver damage", mode="hybrid-rerank", k=2)
    assert {i for i, _ in top} == {0, 2}


def test_unknown_mode_raises():
    import pytest
    s = Searcher(CHUNKS, use_dense=True, encoder=fake_encoder, reranker=fake_scorer)
    with pytest.raises(ValueError):
        s.search("x", mode="nope")
