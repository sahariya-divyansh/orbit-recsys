"""
Core data structures shared across the pipeline.

These are intentionally plain dataclasses (no ORM, no framework) so that
every module in this project — simulator, encoders, ranker, scoring,
dashboard — agrees on exactly one shape for a user, a video and an
interaction. Swapping the simulator for a real dataset (KuaiRec, KuaiRand,
MovieLens) only means writing a loader that emits these same types; nothing
downstream has to change. See `orbit/data/loaders.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EMBED_DIM = 32  # shared dimensionality for all learned/simulated embeddings
NUM_CATEGORIES = 20  # size of the simulated content-category vocabulary

INTENTS = ("learn", "relax", "discover", "find")


@dataclass
class Video:
    video_id: int
    creator_id: int
    category: int  # 0..NUM_CATEGORIES-1, the dominant topic
    duration_sec: float
    upload_step: int  # simulated "time" the video was posted, for cold start
    content_embedding: np.ndarray  # (EMBED_DIM,) multimodal fusion vector
    near_duplicate_group: int  # videos sharing an id here are near-identical
    quality: float  # 0..1 latent production-quality factor
    popularity_prior: float  # 0..1, used only for the "popularity" baseline


@dataclass
class User:
    user_id: int
    long_term_interest: np.ndarray  # (NUM_CATEGORIES,) stable topic affinity
    short_term_interest: np.ndarray  # (NUM_CATEGORIES,) session-local affinity
    taste_embedding: np.ndarray  # (EMBED_DIM,) matches content_embedding space
    cluster_id: int  # behavioral cluster, used for cold-start bandit arms
    session_intent: str = "discover"  # one of INTENTS
    history: list[int] = field(default_factory=list)  # recently watched video_ids
    history_embeddings: list[np.ndarray] = field(default_factory=list)
    joined_step: int = 0
    is_cold_start: bool = False


@dataclass
class Interaction:
    user_id: int
    video_id: int
    watch_ratio: float  # watched_seconds / duration_sec, uncapped (can exceed 1 = rewatch)
    liked: bool
    shared: bool
    commented: bool
    followed_creator: bool
    skipped_early: bool  # true if watch_ratio < 2s equivalent
    regretted: bool  # ground-truth proxy used only to score module E offline
    timestamp_step: int
    session_id: int


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between a (N,D) and b (M,D) -> (N,M)."""
    a_n = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    b_n = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-9)
    return a_n @ b_n.T
