import numpy as np

from orbit.data.schema import NUM_CATEGORIES
from orbit.data.simulator import ShortVideoWorld, WorldConfig


def test_world_is_deterministic_given_seed():
    w1 = ShortVideoWorld(WorldConfig(num_videos=100, num_users=20, seed=42))
    w2 = ShortVideoWorld(WorldConfig(num_videos=100, num_users=20, seed=42))
    assert np.allclose(w1.users[0].long_term_interest, w2.users[0].long_term_interest)
    assert w1.videos[5].category == w2.videos[5].category


def test_near_duplicate_videos_have_similar_embeddings(small_world):
    groups = {}
    for v in small_world.videos:
        groups.setdefault(v.near_duplicate_group, []).append(v)
    real_groups = [g for g in groups.values() if len(g) > 1]
    assert real_groups, "expected at least one near-duplicate group in a 250-video world"
    group = real_groups[0]
    sims = [
        float(np.dot(group[0].content_embedding, v.content_embedding))
        for v in group[1:]
    ]
    assert all(s > 0.85 for s in sims), "near-duplicate group members should be near-identical in embedding space"


def test_interact_returns_valid_interaction(small_world):
    user, video = small_world.users[0], small_world.videos[0]
    inter = small_world.interact(user, video, session_id=1, session_position=0, intent="relax")
    assert 0 <= inter.watch_ratio <= 1.6
    assert isinstance(inter.liked, bool)
    assert inter.user_id == user.user_id
    assert inter.video_id == video.video_id


def test_high_affinity_users_watch_more_than_low_affinity(small_world):
    """A user whose long-term interest is concentrated exactly on a video's
    category should, on average, watch more of it than a user whose
    interest is concentrated on a different category."""
    world = small_world
    video = next(v for v in world.videos if v.category == 0)

    matched_user = world.users[0]
    matched_user.long_term_interest = np.zeros(NUM_CATEGORIES)
    matched_user.long_term_interest[0] = 1.0
    matched_user.short_term_interest = matched_user.long_term_interest.copy()

    mismatched_user = world.users[1]
    mismatched_user.long_term_interest = np.zeros(NUM_CATEGORIES)
    mismatched_user.long_term_interest[1] = 1.0
    mismatched_user.short_term_interest = mismatched_user.long_term_interest.copy()

    # "relax" (not "discover") on purpose: "discover" specifically rewards
    # off-profile/novel categories, which would invert the relationship
    # this test is checking (category match -> higher watch ratio).
    matched_ratios = [world.interact(matched_user, video, 1, i, "relax").watch_ratio for i in range(40)]
    mismatched_ratios = [world.interact(mismatched_user, video, 1, i, "relax").watch_ratio for i in range(40)]
    assert np.mean(matched_ratios) > np.mean(mismatched_ratios)


def test_find_intent_sharply_penalizes_off_profile_categories(small_world):
    world = small_world
    user = world.users[2]
    user.long_term_interest = np.zeros(NUM_CATEGORIES)
    user.long_term_interest[[0, 1]] = 0.5  # top-2 = categories 0 and 1

    on_profile_video = next(v for v in world.videos if v.category == 0)
    off_profile_video = next(v for v in world.videos if v.category == 10)

    on_ratios = [world.interact(user, on_profile_video, 1, i, "find").watch_ratio for i in range(30)]
    off_ratios = [world.interact(user, off_profile_video, 1, i, "find").watch_ratio for i in range(30)]
    assert np.mean(on_ratios) > np.mean(off_ratios) + 0.15
