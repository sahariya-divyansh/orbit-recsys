import numpy as np

from orbit.data.schema import NUM_CATEGORIES
from orbit.modules.cold_start import ColdStartRecommender, ThompsonSamplingBandit
from orbit.modules.intent_classifier import INTENTS, IntentInferenceModel, extract_session_features
from orbit.modules.interest_adapter import DriftDetector, jensen_shannon_divergence
from orbit.modules.repetition_guard import mmr_rerank, recency_weighted_repetition_penalty
from orbit.modules.satisfaction_model import extract_satisfaction_features, train_satisfaction_model


def test_jensen_shannon_divergence_is_zero_for_identical_distributions():
    p = np.array([0.5, 0.3, 0.2])
    assert jensen_shannon_divergence(p, p) < 1e-9


def test_jensen_shannon_divergence_bounded_by_one():
    p = np.array([1.0, 0.0, 0.0])
    q = np.array([0.0, 1.0, 0.0])
    d = jensen_shannon_divergence(p, q)
    assert 0 <= d <= np.log(2) + 1e-6  # JSD with natural log is bounded by ln(2)


def test_drift_detector_blend_weight_rises_with_divergence():
    det = DriftDetector(window=8)
    long_term = np.ones(20) / 20
    for _ in range(8):
        det.observe(0)  # hammer one category -> big divergence from uniform long-term interest
    w_high_drift = det.blend_weight(long_term)

    det2 = DriftDetector(window=8)
    for c in range(8):
        det2.observe(c % 20)  # roughly matches the uniform long-term distribution
    w_low_drift = det2.blend_weight(long_term)

    assert w_high_drift > w_low_drift


def test_mmr_rerank_prefers_relevance_when_no_similarity_conflict():
    ids = [0, 1, 2]
    rel = np.array([0.9, 0.5, 0.1])
    embeddings = np.eye(3)  # all orthogonal -> no diversity pressure
    out = mmr_rerank(ids, rel, embeddings, k=3, lambda_param=0.7)
    assert out == [0, 1, 2]


def test_mmr_rerank_breaks_up_near_duplicates():
    ids = [0, 1, 2]
    rel = np.array([0.9, 0.85, 0.2])
    embeddings = np.array([[1.0, 0.0], [1.0, 0.001], [0.0, 1.0]])  # item 0 and 1 are near-identical
    out = mmr_rerank(ids, rel, embeddings, k=2, lambda_param=0.5)
    # item 2 (the only diverse option) should make it into the top-2 despite lower raw relevance
    assert 2 in out


def test_recency_weighted_penalty_decays_with_distance():
    # recency_weighted_repetition_penalty treats the *last* element of
    # history_embeddings as the most recently watched (matches how
    # SessionState.history_embeddings is appended to in funnel.py).
    rng = np.random.default_rng(0)
    candidate = rng.normal(size=16)
    candidate /= np.linalg.norm(candidate)
    recent = [rng.normal(size=16), candidate]  # watched this exact video most recently
    older = [candidate, rng.normal(size=16)]  # watched it longer ago
    p_recent = recency_weighted_repetition_penalty(candidate, recent, decay=0.5)
    p_older = recency_weighted_repetition_penalty(candidate, older, decay=0.5)
    assert p_recent >= p_older


def test_satisfaction_features_shape_and_defaults():
    f = extract_satisfaction_features([], [], [], [], 0)
    assert f.shape == (6,)
    f2 = extract_satisfaction_features([0.5, 0.9], [False, False], [False, True], [0.5, 0.8], 2)
    assert f2.shape == (6,)


def test_satisfaction_model_beats_chance_on_a_learnable_signal():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.random((n, 6))
    y = (X[:, 5] > 0.6).astype(float)  # label is a clean function of one feature -> easily learnable
    model, history = train_satisfaction_model(X, y, epochs=100)
    assert history["val_auc"][-1] > 0.75


def test_thompson_sampling_converges_to_better_arm():
    bandit = ThompsonSamplingBandit(n_arms=3, seed=0)
    true_rates = [0.1, 0.5, 0.9]
    rng = np.random.default_rng(1)
    for _ in range(300):
        arm = bandit.select_arm()
        reward = float(rng.random() < true_rates[arm])
        bandit.update(arm, reward)
    means = bandit.posterior_means()
    assert int(np.argmax(means)) == 2


def test_intent_probabilities_always_sum_to_one():
    """Regression test: predict_proba was observed to return rows summing
    to ~2.0 for some feature vectors, due to a GaussianMixture numerical
    edge case on near-zero-variance standardized features. That silently
    broke context_term's [0,1] bound in orbit/ranking/scoring.py. Fitted
    on near-degenerate data on purpose, to stress exactly that edge case."""
    rng = np.random.default_rng(0)
    # one feature (index 2, "rewatch_rate") is almost always exactly 0 in
    # real logs — mimic that near-constant column plus a handful of varied
    # sessions, which is what triggered the original bug.
    feats = np.zeros((200, 5))
    feats[:, [0, 1, 3, 4]] = rng.random((200, 4))
    feats[:5, 2] = rng.random(5) * 0.02  # tiny but nonzero variance

    model = IntentInferenceModel().fit(feats)
    model.calibrate(feats[:60], [INTENTS[i % 4] for i in range(60)])

    for _ in range(200):
        probe = rng.random(5)
        probe[2] = rng.choice([0.0, 0.0, 0.0, 0.3])  # occasional out-of-distribution spike
        probs = model.predict_proba(probe)
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-6, f"probabilities summed to {total}, not 1.0"
        assert all(v >= 0 for v in probs.values())


def test_cold_start_bootstrap_interest_sums_to_one():
    centers = np.abs(np.random.default_rng(0).normal(size=(4, 20)))
    recommender = ColdStartRecommender(centers)
    interest = recommender.bootstrap_interest(0)
    assert abs(interest.sum() - 1.0) < 1e-6
