"""Cross-encoder reranking: a second, slower but sharper pass over the top candidates.

A bi-encoder (MiniLM in dense.py) embeds the question and each chunk separately,
so it is fast enough to search all 8,491 chunks. A cross-encoder reads the
question and ONE chunk together, so it can judge how well they match, but it is
too slow for every chunk. Standard pattern: retrieve ~20 cheaply, rerank them.
"""

from __future__ import annotations

from collections.abc import Callable

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

ScoreFn = Callable[[str, list[str]], list[float]]


def load_cross_encoder(model_name: str = DEFAULT_RERANKER) -> ScoreFn:
    """Loaded lazily, like the dense encoder, so tests need no model download."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    return lambda query, texts: [float(s) for s in model.predict([(query, t) for t in texts])]


def rerank(query: str, candidates: list[int], texts: list[str], score: ScoreFn,
           k: int = 5) -> list[tuple[int, float]]:
    """Re-score candidate ids with the cross-encoder and keep the best k."""
    if not candidates:
        return []
    scores = score(query, [texts[i] for i in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:k]
