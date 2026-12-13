"""
Two-tower retrieval model — the same pattern Meta describes using for
Explore/Reels first-stage candidate generation: a user tower and an item
tower, trained so that the dot product of their outputs is high for
positive (user, video) pairs and low otherwise. At serving time the item
tower runs once per video (cached), and the user tower runs once per
request; retrieval becomes an approximate-nearest-neighbor lookup instead
of scoring every video — that's what makes it cheap enough to run first,
over the whole catalog, before the heavier ranker in
`orbit/ranking/multitask_ranker.py` ever sees a candidate.

Loss: sampled softmax (in-batch negatives), the standard choice for
two-tower retrieval at scale (other items in the batch serve as negatives,
so no separate negative-sampling pass is needed).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit.data.schema import EMBED_DIM, NUM_CATEGORIES


class UserTower(nn.Module):
    def __init__(self, out_dim: int = EMBED_DIM, hidden: int = 64):
        super().__init__()
        in_dim = EMBED_DIM + NUM_CATEGORIES  # taste embedding + long-term interest vector
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, taste_embedding: torch.Tensor, interest_vector: torch.Tensor) -> torch.Tensor:
        x = torch.cat([taste_embedding, interest_vector], dim=-1)
        return F.normalize(self.net(x), dim=-1)


class ItemTower(nn.Module):
    def __init__(self, out_dim: int = EMBED_DIM, hidden: int = 64):
        super().__init__()
        in_dim = EMBED_DIM + NUM_CATEGORIES + 2  # content embedding + one-hot category + (duration, quality)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, content_embedding: torch.Tensor, category_onehot: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        x = torch.cat([content_embedding, category_onehot, meta], dim=-1)
        return F.normalize(self.net(x), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, out_dim: int = EMBED_DIM):
        super().__init__()
        self.user_tower = UserTower(out_dim)
        self.item_tower = ItemTower(out_dim)
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, user_feats, item_feats):
        u = self.user_tower(*user_feats)
        v = self.item_tower(*item_feats)
        return u, v

    def in_batch_loss(self, u: torch.Tensor, v: torch.Tensor, v_hard_neg: torch.Tensor | None = None) -> torch.Tensor:
        """Sampled softmax over in-batch negatives: for row i, column i is
        the positive, every other column in the batch is a negative.

        `v_hard_neg`, if given, is a small set of item embeddings mined
        from the current model (see `mine_hard_negatives` below) and
        appended as *extra* columns shared by every row — on top of the
        random in-batch negatives, not instead of them. Random negatives
        are overwhelmingly easy (a cooking video vs. a random dashcam
        clip) and stop teaching the model much after the first few
        epochs; mixing in a few genuinely similar-looking negatives is
        what Huang et al.'s embedding-based-retrieval writeup (Facebook,
        KDD 2020) describes doing for exactly this reason."""
        all_v = v if v_hard_neg is None else torch.cat([v, v_hard_neg], dim=0)
        logits = (u @ all_v.T) / self.temperature.clamp(min=1e-3)
        labels = torch.arange(u.size(0), device=u.device)
        return F.cross_entropy(logits, labels)


def mine_hard_negatives(
    model: TwoTowerModel,
    catalog_videos: list,
    n_pivots: int = 6,
    n_neighbors: int = 8,
    pool_sample: int = 400,
    rng: np.random.Generator | None = None,
):
    """Global hard-negative mining (FaceNet-style semi-hard mining, adapted
    to retrieval): sample a pool of the catalog, embed it with the
    *current* item tower, pick a few random pivot items, and take each
    pivot's current nearest neighbors as the hard-negative set for the
    next training window. These are refreshed periodically (not every
    step) since mining needs a forward pass over the sampled pool and the
    model only changes slowly within a few epochs.

    Returns the list of `Video` objects to use as hard negatives (caller
    turns them into features/embeddings — kept decoupled from torch here
    so this function has no gradient-tracking side effects)."""
    rng = rng or np.random.default_rng()
    pool_idx = rng.choice(len(catalog_videos), size=min(pool_sample, len(catalog_videos)), replace=False)
    pool = [catalog_videos[i] for i in pool_idx]

    model.eval()
    with torch.no_grad():
        feats = batch_item_features(pool)
        vecs = model.item_tower(*feats).numpy()

    n_pivots = min(n_pivots, len(pool))
    pivot_idx = rng.choice(len(pool), size=n_pivots, replace=False)
    hard_video_ids: dict[int, object] = {}
    for p in pivot_idx:
        sims = vecs @ vecs[p]
        order = np.argsort(-sims)
        taken = 0
        for j in order:
            if j == p:
                continue
            hard_video_ids[pool[j].video_id] = pool[j]
            taken += 1
            if taken >= n_neighbors:
                break
    return list(hard_video_ids.values())


def build_user_features(user, device="cpu"):
    taste = torch.tensor(user.taste_embedding, dtype=torch.float32, device=device)
    interest = torch.tensor(user.long_term_interest, dtype=torch.float32, device=device)
    return taste, interest


def build_item_features(video, device="cpu"):
    content = torch.tensor(video.content_embedding, dtype=torch.float32, device=device)
    onehot = F.one_hot(torch.tensor(video.category), num_classes=NUM_CATEGORIES).float().to(device)
    meta = torch.tensor([video.duration_sec / 90.0, video.quality], dtype=torch.float32, device=device)
    return content, onehot, meta


def batch_user_features(users, device="cpu"):
    taste = torch.tensor(np.stack([u.taste_embedding for u in users]), dtype=torch.float32, device=device)
    interest = torch.tensor(np.stack([u.long_term_interest for u in users]), dtype=torch.float32, device=device)
    return taste, interest


def batch_item_features(videos, device="cpu"):
    content = torch.tensor(np.stack([v.content_embedding for v in videos]), dtype=torch.float32, device=device)
    cats = torch.tensor([v.category for v in videos], device=device)
    onehot = F.one_hot(cats, num_classes=NUM_CATEGORIES).float()
    meta = torch.tensor(
        np.stack([[v.duration_sec / 90.0, v.quality] for v in videos]), dtype=torch.float32, device=device
    )
    return content, onehot, meta
