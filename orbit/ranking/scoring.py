"""
The ORBIT scoring function.

    S(u, v) = 0.30·I + 0.25·Q + 0.20·C + 0.15·N + 0.10·D − 0.20·R

This is the single number the whole funnel ultimately ranks by, and it's
deliberately transparent: every term is a named, inspectable quantity
wired to one of the six research modules, not a black-box forward pass.
That's the point of building it this way — a weight can be turned up or
down and you can see *why* the ranking changed, which is exactly what a
pure end-to-end neural ranker denies you.

    I  interest match        cosine/category alignment with the user's
                              drift-adjusted interest (Research Problem A)
    Q  predicted quality      the ranker's predicted watch-ratio, discounted
                              by predicted regret (Research Problem E) —
                              this is what keeps "quality" from collapsing
                              into "whatever maximizes completion"
    C  context / intent fit  how well this video serves the *inferred*
                              session intent — learn / relax / discover /
                              find (Research Problem B), using the GMM's
                              soft probabilities, not a hard label
    N  novelty                freshness (newer uploads get a boost, which
                              is also how a brand-new creator's video gets
                              a chance) blended with how much topical
                              variety this candidate adds to the session
    D  within-batch diversity max-similarity-to-already-selected, i.e. the
                              same quantity MMR uses — computed as the
                              ranked list is assembled, not as a separate
                              post-processing pass bolted on afterward
    R  repetition penalty     recency-weighted similarity to the user's
                              own watch history, plus a hard penalty if
                              this is a known near-duplicate group the
                              user already saw (Research Problem C)

All six terms are normalized to roughly [0, 1] before weighting, so the
configured weights are comparable and tunable (see
`orbit/eval/weight_tuning.py`, which re-fits them with Bayesian
optimization against offline NDCG + the satisfaction proxy instead of
leaving them as a hand-picked guess).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from orbit.data.schema import NUM_CATEGORIES, User, Video
from orbit.modules.repetition_guard import duplicate_group_penalty, recency_weighted_repetition_penalty

DEFAULT_WEIGHTS = {
    "I": 0.30,  # interest match
    "Q": 0.25,  # predicted quality (watch-ratio, regret-discounted)
    "C": 0.20,  # context / intent alignment
    "N": 0.15,  # novelty
    "D": 0.10,  # within-batch diversity
    "R": 0.20,  # repetition penalty (subtracted)
}

_INTENT_COMFORT_DURATION = 20.0  # seconds; used only by the "relax" alignment term


@dataclass
class ScoreBreakdown:
    I: float
    Q: float
    C: float
    N: float
    D: float
    R: float
    weights: dict
    total: float

    def as_dict(self) -> dict:
        return asdict(self)


def interest_term(blended_interest: np.ndarray, video: Video, taste_sim_01: float) -> float:
    category_component = float(blended_interest[video.category]) * NUM_CATEGORIES  # ~[0, a few], peaky dist
    category_component = float(np.clip(category_component / 3.0, 0, 1))  # empirically rescaled to [0,1]
    return float(np.clip(0.6 * category_component + 0.4 * taste_sim_01, 0, 1))


def quality_term(predicted_watch_ratio: float, predicted_regret_prob: float, regret_lambda: float = 0.4) -> float:
    wr_norm = float(np.clip(predicted_watch_ratio / 1.3, 0, 1))
    return float(np.clip(wr_norm * (1 - regret_lambda * predicted_regret_prob), 0, 1))


def context_term(video: Video, user: User, intent_probs: dict[str, float]) -> float:
    """Soft-blends an alignment score per intent, weighted by P(intent)."""
    long_match = float(user.long_term_interest[video.category])
    scores = {
        "learn": video.quality,  # informative/high-production content
        "relax": float(np.clip(1 - abs(video.duration_sec - _INTENT_COMFORT_DURATION) / 40.0, 0, 1)),
        "discover": float(np.clip(1 - long_match * NUM_CATEGORIES, 0, 1)),  # reward the unfamiliar
        "find": float(np.clip(long_match * NUM_CATEGORIES, 0, 1)),  # reward the exact match
    }
    return float(sum(intent_probs.get(intent, 0.0) * score for intent, score in scores.items()))


def novelty_term(video: Video, current_step: int, categories_seen_this_session: list[int], max_age_steps: int = 1000) -> float:
    recency = float(np.clip(1 - (current_step - video.upload_step) / max_age_steps, 0, 1))
    if not categories_seen_this_session:
        category_novelty = 1.0
    else:
        freq = categories_seen_this_session.count(video.category) / len(categories_seen_this_session)
        category_novelty = float(np.clip(1 - freq, 0, 1))
    return float(0.5 * recency + 0.5 * category_novelty)


def diversity_term(candidate_embedding: np.ndarray, selected_embeddings: list[np.ndarray]) -> float:
    if not selected_embeddings:
        return 1.0
    sims = [
        float(np.dot(candidate_embedding, e) / ((np.linalg.norm(candidate_embedding) * np.linalg.norm(e)) + 1e-9))
        for e in selected_embeddings
    ]
    return float(np.clip(1 - max(sims), 0, 1))


def repetition_term(video: Video, history_embeddings: list[np.ndarray], recent_groups: list[int]) -> float:
    emb_pen = recency_weighted_repetition_penalty(video.content_embedding, history_embeddings)
    group_pen = duplicate_group_penalty(video.near_duplicate_group, recent_groups)
    return float(np.clip(max(emb_pen, group_pen), 0, 1))


def score(
    video: Video,
    user: User,
    blended_interest: np.ndarray,
    taste_sim_01: float,
    predicted_watch_ratio: float,
    predicted_regret_prob: float,
    intent_probs: dict[str, float],
    current_step: int,
    categories_seen_this_session: list[int],
    selected_embeddings: list[np.ndarray],
    history_embeddings: list[np.ndarray],
    recent_groups: list[int],
    weights: dict = DEFAULT_WEIGHTS,
) -> ScoreBreakdown:
    I = interest_term(blended_interest, video, taste_sim_01)
    Q = quality_term(predicted_watch_ratio, predicted_regret_prob)
    C = context_term(video, user, intent_probs)
    N = novelty_term(video, current_step, categories_seen_this_session)
    D = diversity_term(video.content_embedding, selected_embeddings)
    R = repetition_term(video, history_embeddings, recent_groups)

    total = weights["I"] * I + weights["Q"] * Q + weights["C"] * C + weights["N"] * N + weights["D"] * D - weights["R"] * R
    return ScoreBreakdown(I=I, Q=Q, C=C, N=N, D=D, R=R, weights=dict(weights), total=float(total))


def assemble_ranked_list(
    candidates: list[Video],
    user: User,
    blended_interest: np.ndarray,
    taste_sims_01: dict[int, float],
    predicted_watch_ratios: dict[int, float],
    predicted_regret_probs: dict[int, float],
    intent_probs: dict[str, float],
    current_step: int,
    history_embeddings: list[np.ndarray],
    recent_groups: list[int],
    k: int,
    weights: dict = DEFAULT_WEIGHTS,
) -> list[tuple[Video, ScoreBreakdown]]:
    """Greedily builds the final list of k videos, recomputing the D
    (within-batch diversity) term against whatever has been selected so
    far — this *is* ORBIT's re-ranking stage; it folds MMR's mechanism
    directly into S(u,v) instead of running it as a separate pass."""
    remaining = list(candidates)
    selected: list[tuple[Video, ScoreBreakdown]] = []
    selected_embeddings: list[np.ndarray] = []
    categories_seen: list[int] = []

    for _ in range(min(k, len(remaining))):
        best_video, best_breakdown, best_idx = None, None, None
        for idx, v in enumerate(remaining):
            breakdown = score(
                video=v,
                user=user,
                blended_interest=blended_interest,
                taste_sim_01=taste_sims_01[v.video_id],
                predicted_watch_ratio=predicted_watch_ratios[v.video_id],
                predicted_regret_prob=predicted_regret_probs[v.video_id],
                intent_probs=intent_probs,
                current_step=current_step,
                categories_seen_this_session=categories_seen,
                selected_embeddings=selected_embeddings,
                history_embeddings=history_embeddings,
                recent_groups=recent_groups,
                weights=weights,
            )
            if best_breakdown is None or breakdown.total > best_breakdown.total:
                best_video, best_breakdown, best_idx = v, breakdown, idx
        selected.append((best_video, best_breakdown))
        selected_embeddings.append(best_video.content_embedding)
        categories_seen.append(best_video.category)
        remaining.pop(best_idx)

    return selected
