"""
Approximate nearest-neighbor retrieval over item-tower embeddings.

This is retrieval stage of the funnel: instead of scoring every video in
the catalog with the (expensive) multi-task ranker, we first cut the
catalog down to a few hundred plausible candidates using nothing but a
vector index over the item tower's output (`orbit/embeddings/two_tower.py`).
Meta's Explore writeup describes exactly this shape — a cheap retrieval
pass, cached on the item side, before any heavier ranking runs.

Backed by FAISS (`IndexIVFFlat`, inverted-file index with flat/exact
distance inside each cell — real approximate search, not a toy), with a
brute-force NumPy fallback so the project still runs if FAISS isn't
installed in a given environment.
"""

from __future__ import annotations

import numpy as np

try:
    import faiss

    _HAS_FAISS = True
except ImportError:  # pragma: no cover - exercised only when faiss-cpu isn't installed
    _HAS_FAISS = False


class ANNIndex:
    def __init__(self, dim: int, n_lists: int = 16, n_probe: int = 4):
        self.dim = dim
        self.ids: np.ndarray | None = None
        self._embeddings: np.ndarray | None = None  # kept for the brute-force fallback
        self._faiss_index = None
        self.n_lists = n_lists
        self.n_probe = n_probe

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None:
        embeddings = embeddings.astype("float32")
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
        self.ids = ids
        self._embeddings = embeddings

        if _HAS_FAISS:
            n_lists = min(self.n_lists, max(1, embeddings.shape[0] // 8))
            quantizer = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quantizer, self.dim, n_lists, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.add(embeddings)
            index.nprobe = min(self.n_probe, n_lists)
            self._faiss_index = index

    def search(self, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (candidate_ids, similarity_scores), both length top_k."""
        query = query.astype("float32").reshape(1, -1)
        query = query / (np.linalg.norm(query) + 1e-9)

        if _HAS_FAISS and self._faiss_index is not None:
            scores, idx = self._faiss_index.search(query, top_k)
            idx, scores = idx[0], scores[0]
            valid = idx >= 0
            return self.ids[idx[valid]], scores[valid]

        # Brute-force cosine fallback (exact, just O(n) instead of sub-linear).
        sims = (self._embeddings @ query.T).ravel()
        top_idx = np.argpartition(-sims, min(top_k, len(sims) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return self.ids[top_idx], sims[top_idx]

    @property
    def backend(self) -> str:
        return "faiss-ivf" if _HAS_FAISS else "numpy-bruteforce"
