import numpy as np
import torch
import torch.nn.functional as F

from orbit.data.schema import NUM_CATEGORIES
from orbit.embeddings.two_tower import TwoTowerModel, batch_item_features, batch_user_features
from orbit.ranking.multitask_ranker import INPUT_DIM, build_ranker_features, train_ranker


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
