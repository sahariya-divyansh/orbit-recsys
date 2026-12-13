"""
Tunes the six ORBIT weights (I, Q, C, N, D, R) with Bayesian optimization
instead of leaving them as a hand-picked guess.

Uses Optuna's Tree-structured Parzen Estimator (TPE) sampler — at each
trial it models P(score | weights) separately for "good" and "bad" past
trials and samples the next candidate from the region the good-trial
distribution favors over the bad-trial one, which converges on good
regions of a 6-dimensional space far faster than grid search once you're
past a few dozen trials, and faster than random search in most regimes
of this size. Each trial's objective is a smaller, faster version of
`orbit/eval/offline_eval.py`'s comparison (fewer users / smaller pool),
since Optuna needs many trials and the full comparison is comparatively
expensive. Deliberately held on a validation slice of users disjoint from
both training and the final-reported-numbers evaluation slice, so the
weights aren't being fit to the same data they're graded on.
"""

from __future__ import annotations

import numpy as np
import optuna

from orbit.data.schema import User
from orbit.data.simulator import ShortVideoWorld
from orbit.eval.metrics import ndcg_at_k, recall_at_k
from orbit.eval.offline_eval import oracle_relevance
from orbit.pipeline.funnel import OrbitFunnel

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _quick_objective_score(
    world: ShortVideoWorld, funnel: OrbitFunnel, val_users: list[User], weights: dict, pool_size: int, k: int, probes: int, rng
) -> float:
    ndcgs, recalls = [], []
    for user in val_users:
        ground_truth = funnel.start_session(user)
        for _ in range(3):  # light warmup, cheaper than the full eval's 5
            v = world.videos[rng.integers(0, len(world.videos))]
            inter = world.interact(user, v, session_id=-1, session_position=0, intent=ground_truth["intent"])
            funnel.record_feedback(user, v, inter)

        pool_idx = rng.choice(len(world.videos), size=min(pool_size, len(world.videos)), replace=False)
        pool = [world.videos[i] for i in pool_idx]
        relevance = oracle_relevance(world, user, pool, intent=ground_truth["intent"], probes=probes)
        engaged = {vid for vid, rel in relevance.items() if rel > 0.5}

        funnel.weights = weights
        ranked, _ = funnel.rank_candidates(user, pool, k=k)
        ids = [v.video_id for v, _ in ranked]
        ndcgs.append(ndcg_at_k(ids, relevance, k))
        recalls.append(recall_at_k(ids, engaged, k))
    return 0.6 * float(np.mean(ndcgs)) + 0.4 * float(np.mean(recalls))


def tune_weights(
    world: ShortVideoWorld,
    funnel: OrbitFunnel,
    val_users: list[User],
    n_trials: int = 30,
    pool_size: int = 60,
    k: int = 10,
    probes: int = 2,
    seed: int = 7,
):
    original_weights = dict(funnel.weights)
    rng = np.random.default_rng(seed)

    def objective(trial: optuna.Trial) -> float:
        weights = {
            "I": trial.suggest_float("I", 0.05, 0.6),
            "Q": trial.suggest_float("Q", 0.05, 0.6),
            "C": trial.suggest_float("C", 0.0, 0.4),
            "N": trial.suggest_float("N", 0.0, 0.4),
            "D": trial.suggest_float("D", 0.0, 0.3),
            "R": trial.suggest_float("R", 0.0, 0.5),
        }
        return _quick_objective_score(world, funnel, val_users, weights, pool_size, k, probes, rng)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    funnel.weights = original_weights  # restore — caller decides whether to adopt the tuned weights
    return study.best_params, study.best_value, study
