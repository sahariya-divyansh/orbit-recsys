"""
Off-policy (counterfactual) evaluation — a second, independent answer to
"does ORBIT actually work," which doesn't lean on the simulator's oracle
reward model the way `orbit/eval/offline_eval.py` does.

That file is explicit about why its NDCG/Recall numbers are only honest
*because* this is a simulator with a fully-specified oracle: a real
system has no oracle to grade itself against. What a real system
usually *does* have is a known (or estimable) logging policy — and here,
by construction (`orbit/pipeline/train_all.py`), that policy is exactly
known: literally uniform-random over the whole catalog. That's enough to
estimate, from logged data alone, what a *different* policy's value
would have been had it been live, with no oracle involved — the same
counterfactual-evaluation problem online advertising and news
recommendation systems solve in production.

Two classical estimators, both standard in the contextual-bandit
literature:

  Inverse Propensity Scoring (IPS) — generalizing the "replay method"
  (Li, Chu, Langford & Wang, WSDM 2011) from top-1 arm selection to a
  top-k slate. A logged event only counts if the actual (uniformly
  random) action it recorded happens to fall inside the *new* policy's
  top-k recommendation for that exact context; its reward is then
  reweighted by the inverse of the known chance of that happening (k/N,
  since the policy's slate doesn't depend on which item the logging
  policy happened to draw — no information leak to correct for). This is
  unbiased, but most logged events simply don't match a much narrower
  top-k, so variance is high unless there's a lot of data.

  Doubly Robust (DR) estimation (Dudik, Langford & Li, ICML 2011) — adds
  a "direct method" term (the ranker's own predicted reward for the
  slate it chose) and uses the IPS term only as a *correction*, applied
  on the rows where a match does occur. Stays unbiased under the same
  propensity argument as IPS even when the reward model is a mediocre
  fit, and has substantially lower variance than plain IPS whenever the
  reward model is even roughly calibrated — which `funnel.predict_watch_ratio`
  (the trained multi-task ranker) should be, per
  `orbit/ranking/multitask_ranker.py`'s own validation numbers.

Both point estimates are reported with a user-level nonparametric
bootstrap confidence interval (resampling whole users/sessions, not
individual swipes, since swipes within a session are correlated).

Honesty note: propensities here are exactly known only because this is a
simulator with a literally-uniform logging policy by construction. A
real deployment logging policy would need to log or estimate its own
propensities explicitly — a genuinely hard problem in its own right that
this project is not claiming to solve. What this module demonstrates is
the *method*, not a claim that it removes the need for the honest
oracle-based comparison this project already relies on elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orbit.data.schema import User
from orbit.data.simulator import ShortVideoWorld
from orbit.eval.offline_eval import popularity_rank
from orbit.pipeline.funnel import OrbitFunnel


@dataclass
class OffPolicyRow:
    matched: bool
    matched_popularity: bool
    reward_logged: float
    reward_hat_logged: float
    reward_hat_topk_mean: float


def simulate_offpolicy_logs(
    world: ShortVideoWorld,
    funnel: OrbitFunnel,
    eval_users: list[User],
    k: int = 10,
    swipes_per_session: int = 15,
    seed: int = 777,
) -> dict[int, list["OffPolicyRow"]]:
    """Generates a *fresh* uniform-random-logged session per eval user —
    never touched by training, intent calibration, or
    `offline_eval.py`'s oracle-based comparison — and, at every swipe,
    asks ORBIT (and notes the fixed popularity top-k) what they would
    have recommended in that exact context *before* revealing the
    logging policy's actual random draw, so there is no information
    leak from the logged action into the policy's own decision. Returns
    rows grouped by user_id so callers can do a user-level block
    bootstrap (swipes within one session are correlated, plain
    swipe-level resampling would understate the true variance)."""
    rng = np.random.default_rng(seed)
    catalog_n = len(world.videos)
    pop_topk_ids = set(popularity_rank(world.videos, k))
    rows_by_user: dict[int, list[OffPolicyRow]] = {}

    for user in eval_users:
        ground_truth = funnel.start_session(user)
        true_intent = ground_truth["intent"]
        user.history, user.history_embeddings = [], []
        rows: list[OffPolicyRow] = []

        for _ in range(swipes_per_session):
            recommended, _ = funnel.recommend(user, k=k)
            recommended_videos = [v for v, _ in recommended]
            recommended_ids = {v.video_id for v in recommended_videos}

            video = world.videos[rng.integers(0, catalog_n)]  # the logging policy's actual, known-propensity draw
            inter = world.interact(user, video, session_id=-1, session_position=0, intent=true_intent)

            # One batched forward pass covers both the reward model's
            # estimate for the policy's own slate and (if distinct) for
            # the specific logged video.
            score_targets = recommended_videos if video.video_id in recommended_ids else recommended_videos + [video]
            r_hat_by_id = funnel.predict_watch_ratios(user, score_targets)
            r_hat_topk_mean = float(np.mean([r_hat_by_id[v.video_id] for v in recommended_videos])) if recommended_videos else 0.0

            rows.append(
                OffPolicyRow(
                    matched=video.video_id in recommended_ids,
                    matched_popularity=video.video_id in pop_topk_ids,
                    reward_logged=float(inter.watch_ratio),
                    reward_hat_logged=r_hat_by_id[video.video_id],
                    reward_hat_topk_mean=r_hat_topk_mean,
                )
            )
            funnel.record_feedback(user, video, inter)

        rows_by_user[user.user_id] = rows

    return rows_by_user


def naive_logged_value(rows: list[OffPolicyRow]) -> float:
    """What the logging (uniform random) policy itself actually achieved,
    on average — the natural floor any real policy should beat."""
    if not rows:
        return 0.0
    return float(np.mean([r.reward_logged for r in rows]))


def ips_value(rows: list[OffPolicyRow], catalog_n: int, k: int) -> float:
    propensity = k / catalog_n
    if not rows:
        return 0.0
    return float(np.mean([r.reward_logged / propensity if r.matched else 0.0 for r in rows]))


def popularity_ips_value(rows: list[OffPolicyRow], catalog_n: int, k: int) -> float:
    propensity = k / catalog_n
    if not rows:
        return 0.0
    return float(np.mean([r.reward_logged / propensity if r.matched_popularity else 0.0 for r in rows]))


def doubly_robust_value(rows: list[OffPolicyRow], catalog_n: int, k: int) -> float:
    propensity = k / catalog_n
    if not rows:
        return 0.0
    terms = []
    for r in rows:
        correction = (r.reward_logged - r.reward_hat_logged) / propensity if r.matched else 0.0
        terms.append(r.reward_hat_topk_mean + correction)
    return float(np.mean(terms))


def bootstrap_ci_by_user(
    rows_by_user: dict[int, list[OffPolicyRow]],
    estimator,
    catalog_n: int,
    k: int,
    n_boot: int = 800,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Nonparametric (Efron) bootstrap, resampled at the *user* level —
    a standard cluster/block bootstrap, needed because swipes from the
    same session are not independent draws. Returns (point, ci_low, ci_high)."""
    user_ids = list(rows_by_user.keys())
    all_rows = [r for rs in rows_by_user.values() for r in rs]
    point = estimator(all_rows, catalog_n, k)
    if len(user_ids) < 2:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_boot)
    for b in range(n_boot):
        sampled_users = rng.choice(user_ids, size=len(user_ids), replace=True)
        boot_rows = [r for uid in sampled_users for r in rows_by_user[uid]]
        boot_values[b] = estimator(boot_rows, catalog_n, k)
    lo, hi = np.percentile(boot_values, [2.5, 97.5])
    return point, float(lo), float(hi)


@dataclass
class OffPolicyResult:
    method: str
    point: float
    ci_low: float
    ci_high: float
    n_swipes: int
    n_matched: int


def run_off_policy_comparison(
    world: ShortVideoWorld,
    funnel: OrbitFunnel,
    eval_users: list[User],
    k: int = 10,
    swipes_per_session: int = 15,
    n_boot: int = 800,
    seed: int = 777,
) -> dict:
    """One call that generates fresh off-policy logs and returns IPS/DR
    estimates (with bootstrap CIs) for ORBIT, the same for a fixed
    global-popularity policy, and the raw logging-policy average as a
    reference floor."""
    rows_by_user = simulate_offpolicy_logs(world, funnel, eval_users, k=k, swipes_per_session=swipes_per_session, seed=seed)
    catalog_n = len(world.videos)
    all_rows = [r for rs in rows_by_user.values() for r in rs]

    orbit_ips = bootstrap_ci_by_user(rows_by_user, ips_value, catalog_n, k, n_boot=n_boot, seed=seed)
    orbit_dr = bootstrap_ci_by_user(rows_by_user, doubly_robust_value, catalog_n, k, n_boot=n_boot, seed=seed + 1)
    pop_ips = bootstrap_ci_by_user(rows_by_user, popularity_ips_value, catalog_n, k, n_boot=n_boot, seed=seed + 2)

    n_matched_orbit = sum(r.matched for r in all_rows)
    n_matched_pop = sum(r.matched_popularity for r in all_rows)

    return {
        "catalog_size": catalog_n,
        "k": k,
        "n_swipes": len(all_rows),
        "naive_logging_policy_value": naive_logged_value(all_rows),
        "orbit_ips": OffPolicyResult("ORBIT (IPS)", *orbit_ips, len(all_rows), n_matched_orbit),
        "orbit_doubly_robust": OffPolicyResult("ORBIT (doubly robust)", *orbit_dr, len(all_rows), n_matched_orbit),
        "popularity_ips": OffPolicyResult("Popularity (IPS)", *pop_ips, len(all_rows), n_matched_pop),
    }
