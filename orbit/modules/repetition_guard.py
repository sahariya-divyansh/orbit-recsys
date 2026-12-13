"""
Research Problem C — repetition detection.

"Different creators keep posting the same trend / meme / recycled clip —
stop showing me five versions of it in a row." Two distinct failure modes,
two mechanisms:

  1. *Exact-ish repeats of what the user already watched.* Tracked via
     recency-weighted cosine similarity against the user's recent
     embedding history (exponential decay — a near-duplicate of something
     watched 2 swipes ago should be penalized harder than one watched 40
     swipes ago).

  2. *Several candidates in the current ranked batch that are near-copies
     of each other* (e.g. retrieval surfaced four reposts of the same
     trending audio). Handled by Maximal Marginal Relevance (Carbonell &
     Goldstein, SIGIR 1998): greedily build the output list, at each step
     picking the candidate that maximizes `lambda * relevance -
     (1 - lambda) * max_similarity_to_already_selected`. This is the same
     algorithm behind "diversify these search results" — it generalizes
     cleanly to short video.

Both plug into `orbit/ranking/scoring.py`: (1) produces the `R` penalty
term in the S(u,v) formula; (2) is applied once, during the final
re-ranking stage of `orbit/pipeline/funnel.py`, after per-item scores are
already computed.
"""

from __future__ import annotations

import numpy as np

from orbit.data.schema import cosine_sim_matrix


def recency_weighted_repetition_penalty(
    candidate_embedding: np.ndarray,
    history_embeddings: list[np.ndarray],
    decay: float = 0.85,
) -> float:
    """Returns a scalar in [0, 1]: how much this candidate repeats
    something the user recently watched. Most-recent history item gets
    weight 1.0, then decays by `decay` per step further back."""
    if not history_embeddings:
        return 0.0
    sims = []
    weight = 1.0
    for emb in reversed(history_embeddings):  # most recent first
        sim = float(np.dot(candidate_embedding, emb) / ((np.linalg.norm(candidate_embedding) * np.linalg.norm(emb)) + 1e-9))
        sims.append(max(sim, 0.0) * weight)
        weight *= decay
    return float(np.clip(max(sims), 0, 1))


def duplicate_group_penalty(candidate_group: int, recent_groups: list[int]) -> float:
    """A harder signal than embedding similarity when we *know* two videos
    are the same repost (same `near_duplicate_group` id): 1.0 if that exact
    group was seen in this session already, else 0.0."""
    return 1.0 if candidate_group in recent_groups else 0.0


def mmr_rerank(
    candidate_ids: list[int],
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    k: int,
    lambda_param: float = 0.7,
) -> list[int]:
    """Maximal Marginal Relevance re-ranking.

    lambda_param close to 1  -> behaves like plain top-k by relevance.
    lambda_param close to 0  -> maximizes diversity, ignoring relevance.
    0.7 is a reasonable default: mostly relevance-driven, with enough
    diversity pressure to break up runs of near-identical content.
    """
    n = len(candidate_ids)
    k = min(k, n)
    sim = cosine_sim_matrix(embeddings, embeddings)  # (n, n)
    selected: list[int] = []
    remaining = set(range(n))

    # Seed with the single highest-relevance candidate.
    first = int(np.argmax(relevance_scores))
    selected.append(first)
    remaining.discard(first)

    while len(selected) < k and remaining:
        best_idx, best_score = None, -1e18
        for idx in remaining:
            max_sim_to_selected = max(sim[idx, s] for s in selected)
            mmr_score = lambda_param * relevance_scores[idx] - (1 - lambda_param) * max_sim_to_selected
            if mmr_score > best_score:
                best_score, best_idx = mmr_score, idx
        selected.append(best_idx)
        remaining.discard(best_idx)

    return [candidate_ids[i] for i in selected]
