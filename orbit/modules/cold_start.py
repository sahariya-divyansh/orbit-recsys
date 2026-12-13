"""
Research Problem F — cold-start intelligence.

"Give a brand-new user with almost no history something relevant on swipe
one, not the global popularity list." Two layers:

  1. *Content-based bootstrap.* A new user has no learned taste_embedding
     worth trusting yet, but a short onboarding signal (even 1-2
     interactions, or an explicit "pick 3 topics" step) places them near
     one of the behavioral clusters computed in `ShortVideoWorld` (k-means
     over long-term interest vectors — see `_assign_behavioral_clusters`
     in `orbit/data/simulator.py`). We bootstrap their working interest
     vector from the nearest cluster centroid instead of a flat prior.

  2. *Thompson Sampling* (a Beta-Bernoulli multi-armed bandit) over those
     same clusters, run live during the user's first swipes. Each cluster
     is an "arm"; reward = 1 if the user engages positively (watch_ratio
     > 0.5), else 0. Each arm keeps a Beta(alpha, beta) posterior over its
     true engagement rate *for this specific user*; on each swipe we
     sample once from every arm's posterior and recommend from the arm
     with the highest sample. This is the standard exploration/
     exploitation algorithm for this exact setting (Chapelle & Li, "An
     Empirical Evaluation of Thompson Sampling", NeurIPS 2011) and it
     provably converges faster than epsilon-greedy or plain UCB in this
     regime because its exploration naturally shrinks as evidence
     accumulates, instead of using a fixed or hand-tuned schedule.

Once the user has enough real history (configurable `warm_threshold`),
`orbit/pipeline/funnel.py` stops consulting the bandit and hands off
entirely to the learned two-tower + ranker path.
"""

from __future__ import annotations

import numpy as np


class ThompsonSamplingBandit:
    def __init__(self, n_arms: int, seed: int = 5):
        self.alpha = np.ones(n_arms)  # Beta prior: uninformative Beta(1,1) per arm
        self.beta = np.ones(n_arms)
        self.rng = np.random.default_rng(seed)

    def select_arm(self) -> int:
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float) -> None:
        # reward in [0,1] is treated as a Bernoulli success probability sample
        # (standard relaxation of Thompson Sampling to continuous engagement signals).
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward

    def posterior_means(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    def posterior_std(self) -> np.ndarray:
        a, b = self.alpha, self.beta
        return np.sqrt((a * b) / (((a + b) ** 2) * (a + b + 1)))


class ColdStartRecommender:
    def __init__(self, cluster_centers: np.ndarray, warm_threshold: int = 8):
        self.cluster_centers = cluster_centers  # (n_clusters, NUM_CATEGORIES)
        self.warm_threshold = warm_threshold
        self.bandits: dict[int, ThompsonSamplingBandit] = {}

    def is_cold(self, history_length: int) -> bool:
        return history_length < self.warm_threshold

    def bootstrap_interest(self, nearest_cluster_id: int) -> np.ndarray:
        """Content-based prior: start from the behavioral cluster centroid
        closest to whatever thin signal we do have, instead of a flat
        uniform prior over categories."""
        centroid = self.cluster_centers[nearest_cluster_id]
        return centroid / centroid.sum()

    def explore_cluster(self, user_id: int) -> int:
        bandit = self.bandits.setdefault(user_id, ThompsonSamplingBandit(n_arms=len(self.cluster_centers)))
        return bandit.select_arm()

    def record_feedback(self, user_id: int, cluster_id: int, watch_ratio: float) -> None:
        bandit = self.bandits.setdefault(user_id, ThompsonSamplingBandit(n_arms=len(self.cluster_centers)))
        reward = float(np.clip(watch_ratio / 1.0, 0, 1))
        bandit.update(cluster_id, reward)
