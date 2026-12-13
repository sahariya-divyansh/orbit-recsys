import numpy as np
import torch
import torch.nn.functional as F

from orbit.data.schema import NUM_CATEGORIES
from orbit.embeddings.two_tower import TwoTowerModel, batch_item_features, batch_user_features, mine_hard_negatives
from orbit.ranking.multitask_ranker import INPUT_DIM, bpr_pairwise_loss, build_ranker_features, train_ranker


def test_ranker_feature_vector_matches_declared_input_dim(small_world):
    user, video = small_world.users[0], small_world.videos[0]
    cat_oh = F.one_hot(torch.tensor(video.category), NUM_CATEGORIES).numpy()
    feats = build_ranker_features(
        user.taste_embedding, user.long_term_interest, user.short_term_interest, np.zeros(32),
        video.content_embedding, cat_oh, video.duration_sec / 90.0, video.quality, video.category,
    )
    assert feats.shape == (INPUT_DIM,)


def test_ranker_avoids_watch_ratio_collapse(small_world):
    """Regression test for a real bug: full-batch multi-task training
    made the watch_ratio head collapse to predicting the dataset mean
    for every input (std ~0.001 across hundreds of very different
    candidates), while the five binary heads trained fine — the shared
    trunk's gradient was dominated by the classification tasks every
    single step, with no mini-batch stochasticity to let the regression
    signal through. Fixed by mini-batch training + early stopping in
    `orbit/ranking/multitask_ranker.py::train_ranker`. This test builds a
    small but genuinely learnable dataset (watch_ratio is a clean
    function of one input feature) and checks the trained model actually
    produces varied, feature-dependent predictions."""
    rng = np.random.default_rng(0)
    n = 1500
    feats = rng.random((n, INPUT_DIM)).astype(np.float32)
    watch_ratio = np.clip(feats[:, 0] * 1.3 + rng.normal(scale=0.05, size=n), 0, 1.6)
    targets = {
        "watch_ratio": watch_ratio,
        "like": (rng.random(n) > 0.9).astype(float),
        "share": (rng.random(n) > 0.95).astype(float),
        "comment": (rng.random(n) > 0.93).astype(float),
        "follow": (rng.random(n) > 0.97).astype(float),
        "skip": (watch_ratio < 0.2).astype(float),
    }

    model, history = train_ranker(feats, targets, epochs=30)
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(feats[-300:], dtype=torch.float32))["watch_ratio"].numpy()

    assert preds.std() > 0.05, f"watch_ratio predictions collapsed to near-constant (std={preds.std():.4f})"
    assert history["val_raw"][-1]["watch_ratio"] < 0.08  # clearly below "just predict the mean" (~var of target)


def test_two_tower_training_reduces_in_batch_loss(small_world):
    torch.manual_seed(0)
    model = TwoTowerModel()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    users = small_world.users[:32]
    videos = small_world.videos[:32]
    uf = batch_user_features(users)
    vf = batch_item_features(videos)

    losses = []
    for _ in range(40):
        u, v = model(uf, vf)
        loss = model.in_batch_loss(u, v)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


def test_bpr_pairwise_loss_ignores_cross_session_pairs():
    """Two rows from *different* sessions must never be compared — a
    high watch_ratio in user A's session says nothing about whether user
    B's video should outrank user C's."""
    pred = torch.tensor([0.9, 0.1, 0.9, 0.1])
    target = torch.tensor([0.9, 0.1, 0.1, 0.9])  # if rows 2,3 (different session) were compared, they'd flip the loss
    same_session = torch.tensor([0, 0, 1, 1])  # rows (0,1) session 0; rows (2,3) session 1

    loss = bpr_pairwise_loss(pred, target, same_session)
    # Row pair (0,1): true order 0>1, pred order 0>1 -> correctly ordered, low loss.
    # Row pair (2,3): true order 3>2, pred order 2>3 -> mis-ordered, high loss.
    # If cross-session pairs leaked in, the overall loss would reflect a mix that
    # this assertion is specifically designed to distinguish from the correct,
    # session-restricted value.
    only_within_session_pairs = torch.tensor([
        -torch.nn.functional.logsigmoid(torch.tensor(0.9 - 0.1)),  # pair (0,1), correctly ordered
        -torch.nn.functional.logsigmoid(torch.tensor(-1.0) * (0.9 - 0.1)),  # pair (2,3), mis-ordered
    ]).mean()
    assert torch.isclose(loss, only_within_session_pairs, atol=1e-5)


def test_bpr_pairwise_loss_decreases_with_training_and_improves_pairwise_accuracy():
    """A model trained with the BPR term should get *better*, not just
    not-worse, at ranking same-session pairs in the right relative order."""
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    n_sessions, rows_per_session = 40, 6
    feats, wr, sess = [], [], []
    for s in range(n_sessions):
        base = rng.random(INPUT_DIM).astype(np.float32)
        for r in range(rows_per_session):
            f = base + rng.normal(scale=0.05, size=INPUT_DIM).astype(np.float32)
            feats.append(f)
            wr.append(float(np.clip(f[0] * 1.3, 0, 1.6)))  # watch_ratio is a clean function of feature 0
            sess.append(s)
    feats = np.stack(feats).astype(np.float32)
    wr = np.array(wr, dtype=np.float32)
    sess_ids = np.array(sess)
    n = len(wr)
    targets = {
        "watch_ratio": wr,
        "like": (rng.random(n) > 0.9).astype(float),
        "share": (rng.random(n) > 0.95).astype(float),
        "comment": (rng.random(n) > 0.93).astype(float),
        "follow": (rng.random(n) > 0.97).astype(float),
        "skip": (wr < 0.2).astype(float),
    }

    model, history = train_ranker(feats, targets, epochs=25, session_ids=sess_ids, bpr_weight=0.3)
    accs = [a for a in history["val_pairwise_accuracy"] if a == a]  # drop NaNs (no valid pairs that epoch)
    assert len(accs) > 0
    assert accs[-1] > 0.6, f"pairwise ranking accuracy too low ({accs[-1]:.3f}) for a clean synthetic signal"


def test_mine_hard_negatives_returns_distinct_videos_not_including_pivots_only(small_world):
    """Hard negatives should be real catalog videos, with no duplicates,
    and (loosely) should differ run to run as the model/sample changes —
    this is a basic sanity check, not a claim about ranking quality."""
    torch.manual_seed(0)
    model = TwoTowerModel()
    rng = np.random.default_rng(3)
    hard_negs = mine_hard_negatives(model, small_world.videos, n_pivots=4, n_neighbors=5, pool_sample=60, rng=rng)

    assert len(hard_negs) > 0
    ids = [v.video_id for v in hard_negs]
    assert len(ids) == len(set(ids)), "hard-negative mining returned duplicate videos"
    assert all(v in small_world.videos for v in hard_negs)


def test_in_batch_loss_with_hard_negatives_stays_finite_and_trains(small_world):
    """Extra hard-negative columns must not break the softmax shape or
    gradient flow — loss should stay finite and still go down."""
    torch.manual_seed(0)
    model = TwoTowerModel()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    users = small_world.users[:32]
    videos = small_world.videos[:32]
    hard_neg_videos = small_world.videos[32:40]
    uf = batch_user_features(users)
    vf = batch_item_features(videos)
    hard_feats = batch_item_features(hard_neg_videos)

    losses = []
    for _ in range(30):
        u, v = model(uf, vf)
        v_hard = model.item_tower(*hard_feats)
        loss = model.in_batch_loss(u, v, v_hard_neg=v_hard)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
