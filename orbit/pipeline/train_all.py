"""
Offline training orchestration: turns a `ShortVideoWorld` into every
trained artifact the funnel needs.

Logging policy: videos are shown to simulated users **uniformly at
random** rather than through some existing biased policy. This mirrors
exactly why the real KuaiRand dataset exists — unbiased logs, where every
item had a known, equal chance of being shown, are what let you evaluate
a recommender honestly instead of just confirming whatever the logging
policy already believed. It costs us some sample efficiency (lots of
logged swipes are low-affinity) but it means every metric reported in
`orbit/eval/offline_eval.py` is trustworthy, not circular.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from orbit.data.schema import NUM_CATEGORIES, Interaction
from orbit.data.simulator import ShortVideoWorld
from orbit.embeddings.two_tower import (
    TwoTowerModel,
    batch_item_features,
    batch_user_features,
    mine_hard_negatives,
)
from orbit.modules.intent_classifier import IntentInferenceModel, extract_session_features
from orbit.modules.satisfaction_model import extract_satisfaction_features, train_satisfaction_model
from orbit.ranking.multitask_ranker import build_ranker_features, train_ranker

HISTORY_CAP = 20


@dataclass
class SessionLog:
    user_id: int
    intent_true: str
    rows: list[dict] = field(default_factory=list)


def simulate_training_logs(
    world: ShortVideoWorld,
    num_sessions: int = 400,
    swipes_per_session: int = 18,
    seed: int = 42,
    eligible_users: list | None = None,
):
    rng = np.random.default_rng(seed)
    logs: list[SessionLog] = []
    pool = eligible_users if eligible_users is not None else world.users

    for session_idx in range(num_sessions):
        user = pool[rng.integers(0, len(pool))]
        state = world.start_session(user)
        user.history, user.history_embeddings = [], []
        slog = SessionLog(user_id=user.user_id, intent_true=state["intent"])

        for pos in range(swipes_per_session):
            video = world.videos[rng.integers(0, len(world.videos))]  # uniform random exposure
            inter = world.interact(user, video, session_id=session_idx, session_position=pos, intent=state["intent"])
            slog.rows.append({"video_id": video.video_id, "interaction": inter})

            user.history.append(video.video_id)
            user.history_embeddings.append(video.content_embedding)
            if len(user.history) > HISTORY_CAP:
                user.history.pop(0)
                user.history_embeddings.pop(0)
            world.decay_mood(user, state)

        logs.append(slog)
    return logs


def train_two_tower_from_logs(
    world: ShortVideoWorld,
    logs: list[SessionLog],
    epochs: int = 80,
    lr: float = 5e-3,
    hard_negative_refresh_every: int = 10,
    seed: int = 11,
):
    """Positive pairs = (user, video) where watch_ratio > 0.5 — the
    standard implicit-feedback cutoff. Trained with in-batch sampled
    softmax (see `orbit/embeddings/two_tower.py`), with the in-batch
    random negatives periodically topped up by *mined hard negatives*
    (`mine_hard_negatives`): every `hard_negative_refresh_every` epochs,
    a fresh set of items the *current* model already finds confusable is
    appended to every batch's softmax denominator for the next window.

    This matters for this project specifically because repetition
    detection (Research Problem C) and retrieval share the same item
    embedding space — hard negatives are, by construction, the near-
    duplicate / same-niche items retrieval most needs to learn to tell
    apart, which random in-batch negatives (almost always from an
    unrelated category) rarely are."""
    rng = np.random.default_rng(seed)
    pos_users, pos_videos = [], []
    user_by_id = {u.user_id: u for u in world.users}
    video_by_id = {v.video_id: v for v in world.videos}
    for slog in logs:
        user = user_by_id[slog.user_id]
        for row in slog.rows:
            if row["interaction"].watch_ratio > 0.5:
                pos_users.append(user)
                pos_videos.append(video_by_id[row["video_id"]])

    model = TwoTowerModel()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batch_size = 64
    history = {"loss": [], "hard_negative_pool_size": []}

    n = len(pos_users)
    hard_neg_videos: list = []
    for epoch in range(epochs):
        if epoch % hard_negative_refresh_every == 0 and len(world.videos) > 20:
            hard_neg_videos = mine_hard_negatives(model, world.videos, rng=rng)
        hard_neg_feats = batch_item_features(hard_neg_videos) if hard_neg_videos else None

        perm = rng.permutation(n)
        epoch_losses = []
        model.train()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            users_b = [pos_users[i] for i in idx]
            videos_b = [pos_videos[i] for i in idx]
            uf = batch_user_features(users_b)
            vf = batch_item_features(videos_b)
            u, v = model(uf, vf)
            v_hard = model.item_tower(*hard_neg_feats) if hard_neg_feats is not None else None
            loss = model.in_batch_loss(u, v, v_hard_neg=v_hard)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))
        history["loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        history["hard_negative_pool_size"].append(len(hard_neg_videos))

    return model, history, n


def train_ranker_from_logs(world: ShortVideoWorld, logs: list[SessionLog], epochs: int = 60):
    """Each row also records which `SessionLog` (i.e. which simulated
    session) it came from, as an integer `session_id` — this is what lets
    `train_ranker`'s auxiliary BPR pairwise loss compare *within-session*
    watch-ratios only, instead of nonsensically comparing two completely
    unrelated users' sessions against each other."""
    user_by_id = {u.user_id: u for u in world.users}
    video_by_id = {v.video_id: v for v in world.videos}
    feats, targets = [], {"watch_ratio": [], "like": [], "share": [], "comment": [], "follow": [], "skip": []}
    session_ids = []

    for session_idx, slog in enumerate(logs):
        user = user_by_id[slog.user_id]
        long_i, short_i = user.long_term_interest, user.short_term_interest
        for row in slog.rows:
            video = video_by_id[row["video_id"]]
            inter: Interaction = row["interaction"]
            cat_oh = F.one_hot(torch.tensor(video.category), NUM_CATEGORIES).numpy()
            f = build_ranker_features(
                user.taste_embedding, long_i, short_i, np.zeros(32), video.content_embedding, cat_oh,
                video.duration_sec / 90.0, video.quality, video.category,
            )
            feats.append(f)
            targets["watch_ratio"].append(inter.watch_ratio)
            targets["like"].append(float(inter.liked))
            targets["share"].append(float(inter.shared))
            targets["comment"].append(float(inter.commented))
            targets["follow"].append(float(inter.followed_creator))
            targets["skip"].append(float(inter.skipped_early))
            session_ids.append(session_idx)

    feats_arr = np.stack(feats)
    targets_arr = {k: np.array(v) for k, v in targets.items()}
    model, history = train_ranker(feats_arr, targets_arr, epochs=epochs, session_ids=np.array(session_ids))
    return model, history, feats_arr.shape[0]


def train_satisfaction_from_logs(logs: list[SessionLog], world: ShortVideoWorld):
    video_by_id = {v.video_id: v for v in world.videos}
    feats, labels = [], []
    for slog in logs:
        wrs, skips, likes, quals = [], [], [], []
        for row in slog.rows:
            inter: Interaction = row["interaction"]
            video = video_by_id[row["video_id"]]
            f = extract_satisfaction_features(wrs + [inter.watch_ratio], skips + [inter.skipped_early], likes + [inter.liked], quals + [video.quality], len(wrs))
            feats.append(f)
            labels.append(float(inter.regretted))
            wrs.append(inter.watch_ratio)
            skips.append(inter.skipped_early)
            likes.append(inter.liked)
            quals.append(video.quality)
    feats_arr, labels_arr = np.stack(feats), np.array(labels)
    model, history = train_satisfaction_model(feats_arr, labels_arr)
    return model, history, feats_arr.shape[0], float(labels_arr.mean())


def fit_intent_model_from_logs(logs: list[SessionLog], world: ShortVideoWorld, calibration_frac: float = 0.3):
    """Three-way honest split: the GMM fits on everything unsupervised
    (no labels used at all); a calibration slice then names each cluster
    by majority vote; accuracy is reported only on the remaining held-out
    slice, which the calibration step never saw."""
    video_by_id = {v.video_id: v for v in world.videos}
    feats, true_intents = [], []
    for slog in logs:
        cats = [video_by_id[r["video_id"]].category for r in slog.rows]
        wrs = [r["interaction"].watch_ratio for r in slog.rows]
        feats.append(extract_session_features(cats, wrs, NUM_CATEGORIES))
        true_intents.append(slog.intent_true)
    feats_arr = np.stack(feats)

    n = len(feats_arr)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    split = int(n * calibration_frac)
    calib_idx, holdout_idx = perm[:split], perm[split:]

    model = IntentInferenceModel().fit(feats_arr)  # unsupervised, sees all features but no labels
    model.calibrate(feats_arr[calib_idx], [true_intents[i] for i in calib_idx])

    preds = [model.predict(feats_arr[i]) for i in holdout_idx]
    truth = [true_intents[i] for i in holdout_idx]
    accuracy = float(np.mean([p == t for p, t in zip(preds, truth)]))
    return model, accuracy, feats_arr
