import numpy as np

from orbit.data.schema import NUM_CATEGORIES
from orbit.ranking.scoring import (
    DEFAULT_WEIGHTS,
    assemble_ranked_list,
    context_term,
    diversity_term,
    interest_term,
    novelty_term,
    quality_term,
    repetition_term,
    score,
)


def test_quality_term_decreases_with_predicted_regret():
    high_regret = quality_term(predicted_watch_ratio=1.0, predicted_regret_prob=0.9)
    low_regret = quality_term(predicted_watch_ratio=1.0, predicted_regret_prob=0.0)
    assert low_regret > high_regret


def test_diversity_term_is_one_when_nothing_selected_yet():
    emb = np.random.default_rng(0).normal(size=32)
    assert diversity_term(emb, []) == 1.0


def test_diversity_term_penalizes_near_duplicate_of_already_selected():
    emb = np.random.default_rng(0).normal(size=32)
    emb = emb / np.linalg.norm(emb)
    d_same = diversity_term(emb, [emb])
    d_different = diversity_term(emb, [-emb])
    assert d_same < 0.05
    assert d_different > 0.9


def test_context_term_learn_tracks_quality_exactly(small_world):
    """context_term's "learn" alignment score is, by design, just the
    video's quality — this pins that formula directly."""
    video = small_world.videos[0]
    user = small_world.users[0]
    learn_score = context_term(video, user, {"learn": 1.0, "relax": 0.0, "discover": 0.0, "find": 0.0})
    assert abs(learn_score - video.quality) < 1e-9


def test_context_term_relax_prefers_comfortable_duration(small_world):
    import copy

    user = small_world.users[0]
    comfortable = copy.copy(small_world.videos[0])
    comfortable.duration_sec = 20.0  # matches _INTENT_COMFORT_DURATION exactly
    far = copy.copy(small_world.videos[0])
    far.duration_sec = 75.0

    relax_only = {"learn": 0.0, "relax": 1.0, "discover": 0.0, "find": 0.0}
    assert context_term(comfortable, user, relax_only) > context_term(far, user, relax_only)


def test_context_term_find_rewards_long_term_category_match(small_world):
    import copy

    user = copy.deepcopy(small_world.users[0])
    user.long_term_interest = np.zeros(NUM_CATEGORIES)
    user.long_term_interest[3] = 1.0  # all affinity on category 3

    matched = copy.copy(small_world.videos[0])
    matched.category = 3
    mismatched = copy.copy(small_world.videos[0])
    mismatched.category = 7

    find_only = {"learn": 0.0, "relax": 0.0, "discover": 0.0, "find": 1.0}
    assert context_term(matched, user, find_only) > context_term(mismatched, user, find_only)


def test_repetition_term_is_high_for_recently_watched_video(small_world):
    v = small_world.videos[0]
    penalty_fresh = repetition_term(v, history_embeddings=[], recent_groups=[])
    penalty_repeat = repetition_term(v, history_embeddings=[v.content_embedding], recent_groups=[])
    assert penalty_repeat > penalty_fresh


def test_score_total_matches_weighted_sum_formula(small_world):
    user = small_world.users[0]
    video = small_world.videos[0]
    blended = user.long_term_interest
    breakdown = score(
        video=video, user=user, blended_interest=blended, taste_sim_01=0.6,
        predicted_watch_ratio=0.7, predicted_regret_prob=0.1,
        intent_probs={"learn": 0.25, "relax": 0.25, "discover": 0.25, "find": 0.25},
        current_step=10, categories_seen_this_session=[], selected_embeddings=[],
        history_embeddings=[], recent_groups=[],
    )
    w = DEFAULT_WEIGHTS
    expected = w["I"] * breakdown.I + w["Q"] * breakdown.Q + w["C"] * breakdown.C + w["N"] * breakdown.N + w["D"] * breakdown.D - w["R"] * breakdown.R
    assert abs(breakdown.total - expected) < 1e-9


def test_assemble_ranked_list_returns_k_distinct_videos(small_world):
    candidates = small_world.videos[:30]
    user = small_world.users[0]
    taste_sims = {v.video_id: 0.5 for v in candidates}
    pred_wr = {v.video_id: 0.6 for v in candidates}
    pred_regret = {v.video_id: 0.1 for v in candidates}
    ranked = assemble_ranked_list(
        candidates, user, user.long_term_interest, taste_sims, pred_wr, pred_regret,
        {"learn": 0.25, "relax": 0.25, "discover": 0.25, "find": 0.25},
        current_step=5, history_embeddings=[], recent_groups=[], k=10,
    )
    ids = [v.video_id for v, _ in ranked]
    assert len(ids) == 10
    assert len(set(ids)) == 10  # no repeats within one assembled list


def test_assemble_ranked_list_diversifies_duplicates(small_world):
    """If most of the candidate pool is one near-duplicate group, ORBIT's
    D/R terms should still break them up rather than returning k copies
    of the same content."""
    groups = {}
    for v in small_world.videos:
        groups.setdefault(v.near_duplicate_group, []).append(v)
    big_group = max(groups.values(), key=len)
    if len(big_group) < 4:
        return  # this seed didn't produce a big enough group; nothing to test
    other = [v for v in small_world.videos if v.near_duplicate_group != big_group[0].near_duplicate_group][:5]
    candidates = big_group[:6] + other
    user = small_world.users[0]
    taste_sims = {v.video_id: 0.5 for v in candidates}
    pred_wr = {v.video_id: 0.7 for v in candidates}
    pred_regret = {v.video_id: 0.1 for v in candidates}
    ranked = assemble_ranked_list(
        candidates, user, user.long_term_interest, taste_sims, pred_wr, pred_regret,
        {"learn": 0.25, "relax": 0.25, "discover": 0.25, "find": 0.25},
        current_step=5, history_embeddings=[], recent_groups=[], k=5,
    )
    chosen_groups = [v.near_duplicate_group for v, _ in ranked]
    assert len(set(chosen_groups)) > 1, "assembled list should not be dominated by a single near-duplicate group"
