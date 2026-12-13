"""
Offline comparison: ORBIT's ranker vs. a plain popularity baseline
("show whatever's already popular", the simplest thing any system could
ship, and still what a lot of cold systems fall back to), over the exact
same candidate pool so the comparison is about ranking quality and not
retrieval luck.

Relevance ground truth for NDCG/Recall comes straight from the
simulator's oracle reward model (`ShortVideoWorld.interact`), averaged
over a few stochastic probes per (user, video) pair to reduce noise. This
is only possible *because* the simulator is fully specified — the same
reason the KuaiRec paper's "fully observed" design is valuable for
research: with every relevance label known, offline evaluation stops
being circular.

Evaluation users are a held-out slice never touched by
`orbit/pipeline/train_all.py`'s training-log simulation, so these numbers
aren't measuring memorization of the training population.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orbit.data.schema import User, Video
from orbit.data.simulator import ShortVideoWorld
from orbit.eval.metrics import gini_coefficient, ndcg_at_k, recall_at_k, shannon_entropy_normalized
from orbit.pipeline.funnel import OrbitFunnel


def split_users(world: ShortVideoWorld, eval_fraction: float = 0.15, seed: int = 99):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(world.users))
    n_eval = max(10, int(len(world.users) * eval_fraction))
    eval_idx, train_idx = ids[:n_eval], ids[n_eval:]
    eval_users = [world.users[i] for i in eval_idx]
    train_users = [world.users[i] for i in train_idx]
    return train_users, eval_users


def oracle_relevance(world: ShortVideoWorld, user: User, videos: list[Video], intent: str, probes: int = 3) -> dict[int, float]:
    """`intent` must match whatever the ranker being evaluated is told
    (or infers) about this session. Intent changes *which* content is
    relevant — in particular "discover" specifically rewards categories
    outside the user's usual taste — so scoring every method against a
    fixed, unrelated intent would reward or punish personalization for
    the wrong reason rather than measuring ranking quality."""
    relevance = {}
    for v in videos:
        draws = [
            world.interact(user, v, session_id=-1, session_position=0, intent=intent).watch_ratio
            for _ in range(probes)
        ]
        relevance[v.video_id] = float(np.mean(draws))
    return relevance


def popularity_rank(candidates: list[Video], k: int) -> list[int]:
    ranked = sorted(candidates, key=lambda v: v.popularity_prior, reverse=True)
    return [v.video_id for v in ranked[:k]]


@dataclass
class ComparisonResult:
    method: str
    mean_ndcg_at_10: float
    mean_recall_at_10: float
    mean_category_entropy: float
    exposure_gini: float
    n_users: int


def run_comparison(
    world: ShortVideoWorld,
    funnel: OrbitFunnel,
    eval_users: list[User],
    pool_size: int = 150,
    k: int = 10,
    probes: int = 3,
    warmup_swipes: int = 5,
) -> list[ComparisonResult]:
    """`warmup_swipes` real swipes are simulated first (random videos,
    under the session's true intent) so the interest-adapter and intent
    modules have something to work with before either method is judged —
    exactly the "after a few swipes" regime recommenders actually operate
    in, rather than a zero-context cold start neither method can win."""
    rng = np.random.default_rng(123)
    exposure_counts = {"orbit": np.zeros(len(world.videos)), "popularity": np.zeros(len(world.videos))}
    per_user = {"orbit": [], "popularity": []}

    for user in eval_users:
        ground_truth = funnel.start_session(user)
        true_intent = ground_truth["intent"]

        for _ in range(warmup_swipes):
            warmup_video = world.videos[rng.integers(0, len(world.videos))]
            inter = world.interact(user, warmup_video, session_id=-1, session_position=0, intent=true_intent)
            funnel.record_feedback(user, warmup_video, inter)

        pool_idx = rng.choice(len(world.videos), size=min(pool_size, len(world.videos)), replace=False)
        pool = [world.videos[i] for i in pool_idx]

        relevance = oracle_relevance(world, user, pool, intent=true_intent, probes=probes)
        engaged_ids = {vid for vid, rel in relevance.items() if rel > 0.5}

        orbit_ranked, _ = funnel.rank_candidates(user, pool, k=k)
        orbit_ids = [v.video_id for v, _ in orbit_ranked]
        orbit_cats = [v.category for v, _ in orbit_ranked]

        pop_ids = popularity_rank(pool, k=k)
        pop_cats = [v.category for v in pool if v.video_id in pop_ids]

        for vid in orbit_ids:
            exposure_counts["orbit"][vid] += 1
        for vid in pop_ids:
            exposure_counts["popularity"][vid] += 1

        per_user["orbit"].append(
            {
                "ndcg": ndcg_at_k(orbit_ids, relevance, k),
                "recall": recall_at_k(orbit_ids, engaged_ids, k),
                "entropy": shannon_entropy_normalized(orbit_cats, 20),
            }
        )
        per_user["popularity"].append(
            {
                "ndcg": ndcg_at_k(pop_ids, relevance, k),
                "recall": recall_at_k(pop_ids, engaged_ids, k),
                "entropy": shannon_entropy_normalized(pop_cats, 20),
            }
        )

    results = []
    for method in ("orbit", "popularity"):
        rows = per_user[method]
        results.append(
            ComparisonResult(
                method=method,
                mean_ndcg_at_10=float(np.mean([r["ndcg"] for r in rows])),
                mean_recall_at_10=float(np.mean([r["recall"] for r in rows])),
                mean_category_entropy=float(np.mean([r["entropy"] for r in rows])),
                exposure_gini=gini_coefficient(exposure_counts[method]),
                n_users=len(rows),
            )
        )
    return results
