"""
Research Problem B — intent-aware recommendations.

"Does the user want to learn, relax, discover, or find something
specific?" No platform gets this label handed to it either — it has to
be inferred from behavior. This module does that in two stages:

  1. `extract_session_features` turns the swipes-so-far into five numbers:
     skip rate, mean watch ratio, rewatch rate (watch_ratio > 1), topic
     diversity (Shannon entropy over watched categories), and session
     length so far.
  2. `IntentInferenceModel` fits a Gaussian Mixture Model over those
     features (soft clustering — a session is e.g. 70% "relax" / 30%
     "discover", not forced into one bucket) and maps each Gaussian
     component to the closest of four hand-specified behavioral
     prototypes for learn / relax / discover / find. This is "prototype
     labeling of unsupervised clusters" — standard practice whenever you
     have structure but no ground-truth labels in production.

Because the simulator *does* carry a hidden true intent per session
(`orbit/data/simulator.py`, `start_session`), `orbit/eval/offline_eval.py`
can still report a real classification accuracy for this module — even
though at serving time the model never gets to see that label, exactly
like a real system wouldn't.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

from orbit.data.schema import INTENTS

FEATURE_NAMES = ("skip_rate", "mean_watch_ratio", "rewatch_rate", "topic_entropy", "session_length_norm")

# Hand-specified behavioral prototypes in the same 5-feature space, used only
# to *label* unsupervised clusters after fitting (not to supervise the fit).
_PROTOTYPES = {
    "learn": np.array([0.10, 0.85, 0.30, 0.20, 0.5]),
    "relax": np.array([0.15, 0.65, 0.15, 0.55, 0.8]),
    "discover": np.array([0.35, 0.55, 0.05, 0.85, 0.6]),
    "find": np.array([0.55, 0.40, 0.02, 0.10, 0.2]),
}


def shannon_entropy(counts: np.ndarray) -> float:
    p = counts / (counts.sum() + 1e-9)
    p = p[p > 0]
    h = float(-(p * np.log(p)).sum())
    return h / np.log(len(counts)) if len(counts) > 1 else 0.0  # normalized to [0,1]


def extract_session_features(categories: list[int], watch_ratios: list[float], num_categories: int) -> np.ndarray:
    """Note on the entropy feature: it is weighted by watch_ratio, not raw
    exposure counts. Exposure (what was *shown*) reflects the logging/
    retrieval policy, not the user — what distinguishes "find" (narrow,
    committed) from "discover" (broad, exploratory) is which categories
    the user actually *engaged with*, so a video they skipped in under a
    second should contribute ~nothing to the diversity signal."""
    if not categories:
        return np.array([0.0, 0.5, 0.0, 0.0, 0.0])
    wr = np.array(watch_ratios)
    skip_rate = float((wr < 0.1).mean())
    mean_wr = float(np.clip(wr.mean(), 0, 1.5) / 1.5)
    rewatch_rate = float((wr > 1.0).mean())
    counts = np.zeros(num_categories)
    for c, r in zip(categories, wr):
        counts[c] += max(r, 0.0)
    entropy = shannon_entropy(counts)
    session_len_norm = float(np.clip(len(categories) / 25.0, 0, 1))
    return np.array([skip_rate, mean_wr, rewatch_rate, entropy, session_len_norm])


class IntentInferenceModel:
    """Unsupervised structure (GMM) + a small calibration step to attach
    human-readable names to clusters.

    Fitting the mixture never sees a single intent label — only the 5
    behavioral features. Naming cluster "3" as "find" instead of "cluster
    3" needs *some* source of ground truth, though, the same way a real
    product team would run a small user survey to figure out what a
    discovered behavioral segment actually represents. `calibrate()` does
    that with a modest labeled sample (majority vote of each cluster's
    labeled members); if none is supplied, it falls back to nearest-
    prototype matching against hand-specified behavioral archetypes.
    Features are standardized before fitting since the five raw features
    live on very different scales (skip_rate in [0, ~0.4], entropy in
    [0, 1]) and GMM covariance estimation is scale-sensitive.
    """

    def __init__(self, n_components: int = 4, seed: int = 11):
        # reg_covar is raised well above sklearn's 1e-6 default: some of our
        # standardized features (e.g. rewatch_rate) are near-constant across
        # most sessions, and a too-tight covariance estimate on them caused
        # predict_proba to occasionally return a row whose entries didn't
        # sum to 1 (see test_intent_probabilities_always_sum_to_one).
        self.gmm = GaussianMixture(n_components=n_components, covariance_type="diag", random_state=seed, n_init=5, reg_covar=1e-3)
        self._component_to_intent: dict[int, str] = {}
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._fitted = False

    def _standardize(self, feature_matrix: np.ndarray) -> np.ndarray:
        return (feature_matrix - self._mean) / self._std

    def fit(self, feature_matrix: np.ndarray) -> "IntentInferenceModel":
        self._mean = feature_matrix.mean(axis=0)
        self._std = feature_matrix.std(axis=0) + 1e-6
        self.gmm.fit(self._standardize(feature_matrix))
        # Default fallback labeling: nearest hand-specified prototype (also
        # standardized the same way), used only until calibrate() is called.
        proto_matrix = np.stack([_PROTOTYPES[name] for name in INTENTS])
        proto_std = self._standardize(proto_matrix)
        for k in range(self.gmm.n_components):
            dists = np.linalg.norm(proto_std - self.gmm.means_[k], axis=1)
            self._component_to_intent[k] = INTENTS[int(np.argmin(dists))]
        self._fitted = True
        return self

    def calibrate(self, feature_matrix: np.ndarray, true_intents: list[str]) -> "IntentInferenceModel":
        """Majority-vote label each component using a labeled sample this
        model was NOT evaluated on (hold out a separate test split in the
        caller to keep the final reported accuracy honest)."""
        components = self.gmm.predict(self._standardize(feature_matrix))
        for k in range(self.gmm.n_components):
            labels_in_k = [t for c, t in zip(components, true_intents) if c == k]
            if labels_in_k:
                values, counts = np.unique(labels_in_k, return_counts=True)
                self._component_to_intent[k] = str(values[int(np.argmax(counts))])
        return self

    def predict_proba(self, features: np.ndarray) -> dict[str, float]:
        """Always returns a valid probability distribution over INTENTS
        (non-negative, sums to 1) — this is enforced explicitly rather
        than just trusted from sklearn's output, because `GaussianMixture.
        predict_proba` can return a row that doesn't exactly sum to 1 when
        a standardized feature has near-zero training variance (see
        `reg_covar` above and `tests/test_modules.py::
        test_intent_probabilities_always_sum_to_one`), and every caller
        downstream (`orbit/ranking/scoring.py`'s context_term) assumes
        these weights are a true convex combination."""
        if not self._fitted:
            raise RuntimeError("call .fit() first")
        probs = self.gmm.predict_proba(self._standardize(features.reshape(1, -1)))[0]
        out = {intent: 0.0 for intent in INTENTS}
        for k, p in enumerate(probs):
            out[self._component_to_intent[k]] += max(float(p), 0.0)
        total = sum(out.values())
        if total < 1e-9:
            return {intent: 1.0 / len(INTENTS) for intent in INTENTS}
        return {intent: v / total for intent, v in out.items()}

    def predict(self, features: np.ndarray) -> str:
        probs = self.predict_proba(features)
        return max(probs, key=probs.get)
