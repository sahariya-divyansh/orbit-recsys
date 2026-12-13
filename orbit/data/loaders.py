"""
Real-dataset loader: KuaiRec -> the same Video/User/Interaction schema
`orbit/data/simulator.py` produces, so every module and the dashboard
work against it unchanged.

This is **not** a drop-in free lunch, and I want to say exactly why,
rather than pretend otherwise:

The simulator is an oracle — it can hand every module a user's true
long_term_interest vector and a video's true content_embedding because
it generated them itself. A real dataset only gives you raw interaction
logs; several fields our schema wants have to be *derived*, and some
research-module ground truth (Research Problem E's regret label, in
particular) simply doesn't exist in KuaiRec's public release at all.
Concretely, loading KuaiRec means:

  - `Video.content_embedding`   derived from KuaiRec's up-to-4 category
                                  tags via a fixed random projection —
                                  a structural placeholder for real
                                  CLIP/Whisper features (exactly the gap
                                  `orbit/embeddings/content_encoder.py`'s
                                  docstring already flags). Swap it for
                                  real multimodal embeddings once you
                                  have frame/audio access.
  - `Video.quality`              proxied by each video's mean watch_ratio
                                  across all users who saw it — a real,
                                  if noisy, signal (not invented).
  - `Video.near_duplicate_group` defaults to one-per-video (no ground
                                  truth near-duplicate labels exist in
                                  KuaiRec) — Research Problem C has to
                                  run purely on embedding similarity here,
                                  which is the realistic setting anyway.
  - `User.long_term_interest`    a real signal: the user's own
                                  watch_ratio-weighted category histogram.
  - `User.taste_embedding`       the watch_ratio-weighted average of
                                  their watched videos' content_embedding.
  - `Interaction.liked`          KuaiRec ships no explicit like column;
                                  its own README's suggested convention
                                  (watch_ratio > 2.0, i.e. a full rewatch)
                                  is used here, cited as such.
  - share / comment / follow     not available at interaction grain in
                                  the public release -> always False here.
  - `Interaction.regretted`      has **no real ground truth** in KuaiRec.
                                  Left as False throughout; a model
                                  trained on simulator data can still run
                                  *inference* on real sessions, but you
                                  cannot evaluate Research Problem E's
                                  accuracy against real labels without
                                  separate longitudinal/survey data.

Expected files (see `scripts/download_real_data.sh`):
    data/raw/KuaiRec/data/{small_matrix,big_matrix}.csv
    data/raw/KuaiRec/data/item_categories.csv
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from orbit.data.schema import EMBED_DIM, Interaction, User, Video

REWATCH_AS_LIKE_THRESHOLD = 2.0  # per KuaiRec's own README convention


def _category_projection(num_tags: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    proj = rng.normal(size=(num_tags, EMBED_DIM))
    return proj / np.linalg.norm(proj, axis=1, keepdims=True)


def _parse_tag_list(raw) -> list[int]:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    try:
        parsed = ast.literal_eval(str(raw))
        return list(parsed) if isinstance(parsed, (list, tuple)) else [int(parsed)]
    except (ValueError, SyntaxError):
        return [0]


def load_kuairec(data_dir: str, matrix: str = "small", max_rows: int | None = None):
    """Returns (videos, users, interactions) built from a local KuaiRec
    checkout. `matrix` is "small" (fully observed, ~4.7M rows, recommended
    for offline evaluation) or "big" (sparser, ~12.5M rows)."""
    root = Path(data_dir)
    inter_path = root / "data" / f"{matrix}_matrix.csv"
    cat_path = root / "data" / "item_categories.csv"
    if not inter_path.exists() or not cat_path.exists():
        raise FileNotFoundError(
            f"Expected {inter_path} and {cat_path}. Run scripts/download_real_data.sh and follow its "
            "KuaiRec instructions, or point data_dir at an existing KuaiRec checkout."
        )

    interactions_df = pd.read_csv(inter_path, nrows=max_rows)
    categories_df = pd.read_csv(cat_path)
    tag_col = next(c for c in categories_df.columns if c != "video_id")
    categories_df["_tags"] = categories_df[tag_col].apply(_parse_tag_list)

    all_tags = sorted({t for tags in categories_df["_tags"] for t in tags})
    tag_to_idx = {t: i for i, t in enumerate(all_tags)}
    projection = _category_projection(len(all_tags))

    video_tags = dict(zip(categories_df["video_id"], categories_df["_tags"]))
    video_quality = interactions_df.groupby("video_id")["watch_ratio"].mean().clip(0, 1.5) / 1.5

    videos: dict[int, Video] = {}
    for video_id, tags in video_tags.items():
        idxs = [tag_to_idx[t] for t in tags if t in tag_to_idx]
        primary_category = idxs[0] if idxs else 0
        embedding = projection[idxs].mean(axis=0) if idxs else projection[0]
        embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
        videos[video_id] = Video(
            video_id=int(video_id),
            creator_id=-1,  # not present in this file
            category=primary_category % 20,  # fold KuaiRec's tag space onto our NUM_CATEGORIES-sized slot
            duration_sec=15.0,  # overwritten below from real data where available
            upload_step=0,
            content_embedding=embedding,
            near_duplicate_group=int(video_id),  # no ground truth available — see module docstring
            quality=float(video_quality.get(video_id, 0.5)),
            popularity_prior=0.0,  # filled in below
        )

    counts = interactions_df["video_id"].value_counts()
    max_count = counts.max() if len(counts) else 1
    for video_id, video in videos.items():
        video.popularity_prior = float(counts.get(video_id, 0) / max_count)

    if "video_duration" in interactions_df.columns:
        durations = interactions_df.groupby("video_id")["video_duration"].mean() / 1000.0  # ms -> s, per KuaiRec docs
        for video_id, video in videos.items():
            if video_id in durations.index:
                video.duration_sec = float(np.clip(durations[video_id], 1, 120))

    users: dict[int, User] = {}
    interactions: list[Interaction] = []
    for user_id, group in interactions_df.groupby("user_id"):
        category_weight = np.ones(20) * 1e-6
        taste_acc = np.zeros(EMBED_DIM)
        taste_weight = 1e-6
        for _, row in group.iterrows():
            video = videos.get(row["video_id"])
            if video is None:
                continue
            wr = float(row["watch_ratio"])
            category_weight[video.category] += max(wr, 0.0)
            taste_acc += video.content_embedding * max(wr, 0.0)
            taste_weight += max(wr, 0.0)
            interactions.append(
                Interaction(
                    user_id=int(user_id),
                    video_id=int(row["video_id"]),
                    watch_ratio=wr,
                    liked=wr > REWATCH_AS_LIKE_THRESHOLD,
                    shared=False,
                    commented=False,
                    followed_creator=False,
                    skipped_early=wr < 0.1,
                    regretted=False,  # no ground truth available — see module docstring
                    timestamp_step=int(row.get("timestamp", 0)),
                    session_id=-1,  # KuaiRec doesn't segment into sessions
                )
            )
        taste = taste_acc / taste_weight
        taste = taste / (np.linalg.norm(taste) + 1e-9)
        users[user_id] = User(
            user_id=int(user_id),
            long_term_interest=category_weight / category_weight.sum(),
            short_term_interest=category_weight / category_weight.sum(),
            taste_embedding=taste,
            cluster_id=0,
            is_cold_start=len(group) < 8,
        )

    return list(videos.values()), list(users.values()), interactions
