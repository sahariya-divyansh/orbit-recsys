"""
Research Problem A — real-time interest adaptation.

"You usually watch programming videos, but today you're into travel —
the algorithm should notice without rewriting your whole profile."

Two complementary mechanisms, both real and both testable against the
simulator's hidden mood-shift ground truth (`WorldConfig.mood_shift_prob`
in `orbit/data/simulator.py`):

  1. `DriftDetector` — classical and cheap. Keeps a sliding window of the
     categories watched this session, turns it into a distribution, and
     measures its Jensen-Shannon divergence from the user's long-term
     interest distribution. JSD is bounded in [0, 1], symmetric, and
     always finite (unlike KL), which is why it's the standard choice for
     this kind of drift test. A logistic gate turns the divergence into a
     blend weight: low divergence -> trust long-term interest; high
     divergence -> trust the session.

  2. `SessionAttentionEncoder` — a small Transformer encoder (self-attention
     over the embeddings of the last K watched videos, weighted by how
     much of each video was watched) that produces a learned session
     vector. This is the same mechanism HSTU / session-based
     recommenders use (treat the watch sequence like a sentence); it can
     pick up multi-signal drift (e.g. a mix of two new topics) that a
     single scalar divergence score can't represent.

Both feed `orbit/ranking/scoring.py`: the drift-gated blend produces the
`C` (context/intent-alignment) term; the attention vector is also consumed
directly inside `orbit/ranking/multitask_ranker.py` for session-aware
ranking.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit.data.schema import EMBED_DIM, NUM_CATEGORIES


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p / (p.sum() + 1e-9)
    q = q / (q.sum() + 1e-9)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + 1e-12) + 1e-12)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class DriftDetector:
    """Sliding-window category-distribution drift test (JS divergence)."""

    def __init__(self, window: int = 8, drift_midpoint: float = 0.12, drift_slope: float = 25.0):
        self.window = window
        self.drift_midpoint = drift_midpoint
        self.drift_slope = drift_slope
        self.recent_categories: deque[int] = deque(maxlen=window)

    def observe(self, category: int) -> None:
        self.recent_categories.append(category)

    def session_distribution(self) -> np.ndarray:
        dist = np.ones(NUM_CATEGORIES) * 1e-3  # Laplace smoothing so JSD stays well-behaved early in a session
        for c in self.recent_categories:
            dist[c] += 1.0
        return dist / dist.sum()

    def drift_score(self, long_term_interest: np.ndarray) -> float:
        if len(self.recent_categories) < 3:
            return 0.0  # not enough signal yet -> don't overreact to the first swipe
        return jensen_shannon_divergence(self.session_distribution(), long_term_interest)

    def blend_weight(self, long_term_interest: np.ndarray) -> float:
        """Returns w in [0, 1]: how much to trust the *session* over the
        long-term profile. A logistic gate centered at `drift_midpoint`."""
        d = self.drift_score(long_term_interest)
        return float(1.0 / (1.0 + np.exp(-self.drift_slope * (d - self.drift_midpoint))))

    def blended_interest(self, long_term_interest: np.ndarray, session_interest: np.ndarray) -> tuple[np.ndarray, float]:
        w = self.blend_weight(long_term_interest)
        blended = (1 - w) * long_term_interest + w * session_interest
        return blended / blended.sum(), w


class SessionAttentionEncoder(nn.Module):
    """Self-attention over the embeddings of recently watched videos.

    Each position is weighted by its watch_ratio before attention (a video
    you skipped in 1 second should influence the session vector far less
    than one you watched twice), then a single learned query attends over
    the sequence (pooling), producing one session vector.
    """

    def __init__(self, dim: int = EMBED_DIM, n_heads: int = 4, max_len: int = 20):
        super().__init__()
        self.dim = dim
        self.pos_embed = nn.Embedding(max_len, dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, history_embeddings: torch.Tensor, watch_ratios: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        history_embeddings: (batch, seq_len, dim)
        watch_ratios: (batch, seq_len) in [0, ~1.6], used as attention bias
        returns: (session_vector (batch, dim), attention_weights (batch, seq_len))
        """
        b, seq_len, _ = history_embeddings.shape
        positions = torch.arange(seq_len, device=history_embeddings.device).unsqueeze(0).expand(b, -1)
        x = history_embeddings + self.pos_embed(positions)

        key_padding_mask = None
        # Engagement-weighted bias: down-weight skipped videos directly in the values
        engagement = watch_ratios.clamp(max=1.5).unsqueeze(-1)
        x = x * (0.3 + 0.7 * engagement)  # skipped (ratio~0) videos contribute a residual 0.3, not zero

        query = self.query.expand(b, -1, -1)
        attended, weights = self.attn(query, x, x, key_padding_mask=key_padding_mask, need_weights=True)
        session_vec = self.norm(self.out(attended.squeeze(1)))
        return session_vec, weights.squeeze(1)  # weights: (batch, seq_len)


class RealTimeInterestAdapter:
    """Glue: owns one DriftDetector per user session and exposes the final
    blended interest vector + session embedding used downstream."""

    def __init__(self):
        self.detectors: dict[int, DriftDetector] = {}
        self.attention_encoder = SessionAttentionEncoder()

    def start_session(self, user_id: int) -> None:
        self.detectors[user_id] = DriftDetector()

    def observe_swipe(self, user_id: int, category: int) -> None:
        self.detectors[user_id].observe(category)

    def current_blend(self, user_id: int, long_term_interest: np.ndarray, short_term_interest: np.ndarray):
        det = self.detectors.setdefault(user_id, DriftDetector())
        return det.blended_interest(long_term_interest, short_term_interest)

    def session_embedding(self, history_embeddings: np.ndarray, watch_ratios: np.ndarray) -> np.ndarray:
        if history_embeddings.shape[0] == 0:
            return np.zeros(EMBED_DIM)
        with torch.no_grad():
            h = torch.tensor(history_embeddings, dtype=torch.float32).unsqueeze(0)
            r = torch.tensor(watch_ratios, dtype=torch.float32).unsqueeze(0)
            vec, _ = self.attention_encoder(h, r)
        return vec.squeeze(0).numpy()
