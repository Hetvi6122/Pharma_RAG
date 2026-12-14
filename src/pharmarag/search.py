"""One place that builds the retrievers, so the CLI and the evaluator search the same way."""

from __future__ import annotations

from pathlib import Path

from pharmarag.bm25 import BM25
from pharmarag.hybrid import rrf

EMB_CACHE = Path("data/emb.npy")


def chunk_to_text(c: dict) -> str:
    """Prefix drug + section so both retrievers can match on them."""
    return f"{c['drug']} {c['generic_name']} {c['section']}: {c['text']}"


MODES = ["bm25", "dense", "hybrid", "rerank", "hybrid-rerank"]
POOL = 20  # candidates per retriever before fusion or reranking


class Searcher:
    def __init__(self, chunks: list[dict], use_dense: bool = True, encoder=None, reranker=None):
        self.chunks = chunks
        self.texts = texts = [chunk_to_text(c) for c in chunks]
        self.bm25 = BM25(texts)
        self._reranker = reranker  # loaded on first rerank call if not given
        self.dense = None
        if use_dense:
            from pharmarag.dense import DenseIndex, load_encoder

            self.dense = DenseIndex(encoder or load_encoder())
            self.dense.build(texts, cache=None if encoder else EMB_CACHE)

    def search(self, query: str, mode: str = "hybrid", k: int = 5) -> list[tuple[int, float]]:
        if mode == "bm25":
            return self.bm25.search(query, k=k)
        if self.dense is None:
            raise ValueError("dense index not built; create Searcher(use_dense=True)")
        if mode == "dense":
            return self.dense.search(query, k=k)
        pool = max(k * 4, POOL)
        de = [i for i, _ in self.dense.search(query, k=pool)]
        if mode == "rerank":
            return self._rerank(query, de, k)
        bm = [i for i, _ in self.bm25.search(query, k=pool)]
        if mode == "hybrid":
            return rrf([bm, de], top_n=k)
        if mode == "hybrid-rerank":
            candidates = list(dict.fromkeys(de + bm))  # union, keeps order, no duplicates
            return self._rerank(query, candidates, k)
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")

    def _rerank(self, query: str, candidates: list[int], k: int) -> list[tuple[int, float]]:
        from pharmarag.rerank import load_cross_encoder, rerank

        if self._reranker is None:
            self._reranker = load_cross_encoder()
        return rerank(query, candidates, self.texts, self._reranker, k)
