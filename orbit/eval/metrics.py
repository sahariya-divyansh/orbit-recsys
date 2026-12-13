"""
Standard information-retrieval / recsys metrics, implemented directly
(no hidden framework magic) since they're small and worth being able to
read line by line.
"""

from __future__ import annotations

import numpy as np


def dcg_at_k(relevance_in_rank_order: list[float], k: int) -> float:
    rel = relevance_in_rank_order[:k]
    return float(sum(r / np.log2(i + 2) for i, r in enumerate(rel)))  # positions are 1-indexed -> log2(i+2)


def ndcg_at_k(ranked_ids: list[int], relevance: dict[int, float], k: int) -> float:
    """relevance: full relevance lookup for every item that *could* have
    been ranked (needed to compute the ideal/IDCG ordering)."""
    rel_in_order = [relevance.get(i, 0.0) for i in ranked_ids]
    dcg = dcg_at_k(rel_in_order, k)
    ideal_order = sorted(relevance.values(), reverse=True)
    idcg = dcg_at_k(ideal_order, k)
    return float(dcg / idcg) if idcg > 0 else 0.0


def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hit = len(set(ranked_ids[:k]) & relevant_ids)
    return float(hit / len(relevant_ids))


def shannon_entropy_normalized(values: list[int], num_bins: int) -> float:
    counts = np.zeros(num_bins)
    for v in values:
        counts[v] += 1
    p = counts / (counts.sum() + 1e-9)
    p = p[p > 0]
    h = float(-(p * np.log(p)).sum())
    return h / np.log(num_bins) if num_bins > 1 else 0.0


def gini_coefficient(exposure_counts: np.ndarray) -> float:
    """Measures how unequally exposure/recommendation slots are
    distributed across items — 0 is perfectly equal, 1 is maximally
    unequal (one item gets everything). Used to check that ORBIT's
    novelty/diversity terms actually give newer and smaller creators a
    chance, rather than funneling every session toward the same handful
    of already-popular videos."""
    x = np.sort(np.asarray(exposure_counts, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)
