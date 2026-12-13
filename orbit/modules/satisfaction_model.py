"""
Research Problem E — long-term satisfaction prediction.

"Will the user still think this was worth watching after the session
ends?" This is deliberately *not* the same as predicted watch-ratio.
A user can finish a video (or even rewatch it) and still feel, in
hindsight, that the last 20 minutes were a waste — the simulator encodes
exactly that (`Interaction.regretted` in `orbit/data/simulator.py` is a
function of binge pressure and content quality, independent of
watch_ratio by construction).

`SatisfactionNet` is a small MLP trained to predict P(regret) from
session-level features that are available in real time (no access to the
ground-truth label, obviously — only to engagement signals a real system
already has): rolling watch-ratio, skip rate, like rate, average content
quality proxy (completion + non-skip rate as a stand-in for an
unobservable "quality" ground truth), and how long the current binge has
gone on.

Why this matters for the product, not just the metric: a ranker optimized
purely for predicted watch-time will happily serve content that maximizes
in-session completion while quietly increasing predicted regret. Wiring
this model's output into the scoring function (`orbit/ranking/scoring.py`,
the `Q` term is penalized by predicted regret) is what keeps ORBIT
honest about optimizing for "worth it," not just "watched."
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

SAT_FEATURE_DIM = 6


def extract_satisfaction_features(
    watch_ratios: list[float],
    skipped_flags: list[bool],
    liked_flags: list[bool],
    quality_proxy: list[float],
    session_position: int,
) -> np.ndarray:
    if not watch_ratios:
        return np.zeros(SAT_FEATURE_DIM)
    wr = np.array(watch_ratios)
    return np.array(
        [
            float(np.clip(wr.mean(), 0, 1.5) / 1.5),
            float(wr[-5:].mean() / 1.5) if len(wr) else 0.0,  # recent (last 5) trend
            float(np.mean(skipped_flags)),
            float(np.mean(liked_flags)),
            float(np.mean(quality_proxy)) if quality_proxy else 0.5,
            float(np.clip(session_position / 30.0, 0, 1)),  # binge-length pressure
        ]
    )


class SatisfactionNet(nn.Module):
    """Predicts P(session-level regret) from rolling engagement features."""

    def __init__(self, in_dim: int = SAT_FEATURE_DIM, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def train_satisfaction_model(
    features: np.ndarray, labels: np.ndarray, epochs: int = 150, lr: float = 5e-3, seed: int = 3
) -> tuple[SatisfactionNet, dict]:
    torch.manual_seed(seed)
    model = SatisfactionNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    n = len(features)
    split = int(n * 0.8)
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    history = {"train_loss": [], "val_auc": []}
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        opt.step()
        history["train_loss"].append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val).numpy()
        try:
            auc = roc_auc_score(y_val.numpy(), val_pred) if y_val.unique().numel() > 1 else 0.5
        except ValueError:
            auc = 0.5
        history["val_auc"].append(float(auc))

    return model, history
