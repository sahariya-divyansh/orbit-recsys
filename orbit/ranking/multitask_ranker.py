"""
The late-stage ranker — the heaviest model in the funnel, run only on the
few hundred candidates that survive retrieval (see `orbit/pipeline/funnel.py`).

Architecture: a shared trunk (wide-and-deep: raw embeddings concatenated
with a handful of explicit dot-product interaction features, the way
Meta's Explore writeup describes mixing learned and hand-engineered
features) feeding six task-specific heads — predicted watch-ratio, and
P(like) / P(share) / P(comment) / P(follow) / P(skip-in-under-2-seconds).
This mirrors what Meta's engineering posts describe the real Reels/Explore
ranker predicting (watch-time, multiple engagement actions, and a strong
negative "skip" signal) simultaneously, from one shared representation.

Multi-task loss uses *homoscedastic uncertainty weighting*
(Kendall, Gal & Cipolla, CVPR 2018, "Multi-Task Learning Using Uncertainty
to Weigh Losses"): each task gets a learned log-variance; the task's loss
is divided by 2*sigma^2 and `log(sigma)` is added back in. Tasks the model
is less certain about automatically get down-weighted, instead of hand-
tuning six fixed loss weights — which matters here because share/comment/
follow are extremely sparse (a handful of positives per thousand
interactions) and would otherwise be drowned out by the much more
frequent watch-ratio signal.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit.data.schema import EMBED_DIM, NUM_CATEGORIES

TASKS = ("watch_ratio", "like", "share", "comment", "follow", "skip")
INPUT_DIM = (
    EMBED_DIM  # user taste embedding
    + NUM_CATEGORIES  # long-term interest
    + NUM_CATEGORIES  # blended short-term interest
    + EMBED_DIM  # session attention vector (from interest_adapter)
    + EMBED_DIM  # video content embedding
    + NUM_CATEGORIES  # video category one-hot
    + 2  # duration_norm, quality
    + 3  # explicit interactions: taste_dot, long_interest_dot, short_interest_dot
)


def build_ranker_features(
    user_taste: np.ndarray,
    long_interest: np.ndarray,
    short_interest: np.ndarray,
    session_vec: np.ndarray,
    video_embedding: np.ndarray,
    category_onehot: np.ndarray,
    duration_norm: float,
    quality: float,
    video_category: int,
) -> np.ndarray:
    taste_dot = float(np.dot(user_taste, video_embedding))
    long_dot = float(long_interest[video_category])
    short_dot = float(short_interest[video_category])
    return np.concatenate(
        [
            user_taste,
            long_interest,
            short_interest,
            session_vec,
            video_embedding,
            category_onehot,
            [duration_norm, quality],
            [taste_dot, long_dot, short_dot],
        ]
    ).astype(np.float32)


class MultiTaskRanker(nn.Module):
    def __init__(self, in_dim: int = INPUT_DIM, hidden: tuple[int, ...] = (256, 128, 64), dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.trunk = nn.Sequential(*layers)

        self.head_watch_ratio = nn.Linear(prev, 1)  # regression, squashed to [0, 1.6] at inference
        self.head_like = nn.Linear(prev, 1)
        self.head_share = nn.Linear(prev, 1)
        self.head_comment = nn.Linear(prev, 1)
        self.head_follow = nn.Linear(prev, 1)
        self.head_skip = nn.Linear(prev, 1)

        # Learned homoscedastic uncertainty (log variance) per task, for loss weighting.
        self.log_vars = nn.Parameter(torch.zeros(len(TASKS)))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(x)
        return {
            "watch_ratio": torch.sigmoid(self.head_watch_ratio(z)).squeeze(-1) * 1.6,
            "like": torch.sigmoid(self.head_like(z)).squeeze(-1),
            "share": torch.sigmoid(self.head_share(z)).squeeze(-1),
            "comment": torch.sigmoid(self.head_comment(z)).squeeze(-1),
            "follow": torch.sigmoid(self.head_follow(z)).squeeze(-1),
            "skip": torch.sigmoid(self.head_skip(z)).squeeze(-1),
        }

    def multitask_loss(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        mse = nn.functional.mse_loss(preds["watch_ratio"], targets["watch_ratio"], reduction="mean")
        bce = {t: nn.functional.binary_cross_entropy(preds[t].clamp(1e-6, 1 - 1e-6), targets[t]) for t in TASKS[1:]}
        raw_losses = {"watch_ratio": mse, **bce}

        total = torch.tensor(0.0)
        per_task_weighted = {}
        for i, task in enumerate(TASKS):
            log_var = self.log_vars[i]
            precision = torch.exp(-log_var)
            weighted = precision * raw_losses[task] + log_var
            per_task_weighted[task] = weighted
            total = total + weighted
        return total, {"raw": {k: float(v.item()) for k, v in raw_losses.items()}, "weighted": {k: float(v.item()) for k, v in per_task_weighted.items()}}


def pairwise_ranking_accuracy(pred_watch_ratio: torch.Tensor, watch_ratio_target: torch.Tensor, session_ids: torch.Tensor, margin_eps: float = 1e-3) -> float:
    """Human-readable companion to `bpr_pairwise_loss`: of all same-session
    pairs with a real watch-ratio difference, what fraction did the model
    rank in the correct relative order? 0.5 = coin flip, 1.0 = perfect
    ordering. Unlike the BPR loss value itself (which is on an
    unbounded log-odds scale), this is directly comparable across runs."""
    n = pred_watch_ratio.shape[0]
    if n < 2:
        return float("nan")
    same_session = session_ids.unsqueeze(0) == session_ids.unsqueeze(1)
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pred_watch_ratio.device), diagonal=1)
    wr_diff = watch_ratio_target.unsqueeze(0) - watch_ratio_target.unsqueeze(1)
    valid = same_session & upper & (wr_diff.abs() > margin_eps)
    if not valid.any():
        return float("nan")
    pred_diff = pred_watch_ratio.unsqueeze(0) - pred_watch_ratio.unsqueeze(1)
    correct = (torch.sign(wr_diff) == torch.sign(pred_diff))[valid]
    return float(correct.float().mean().item())


def bpr_pairwise_loss(pred_watch_ratio: torch.Tensor, watch_ratio_target: torch.Tensor, session_ids: torch.Tensor, margin_eps: float = 1e-3) -> torch.Tensor:
    """Bayesian Personalized Ranking loss (Rendle et al., UAI 2009),
    restricted to pairs from the *same* session.

    The six task heads above are all pointwise (regress/classify one
    item at a time), which is the wrong objective for a *ranker* in the
    strict sense: pointwise losses can be minimized perfectly by a model
    that gets every item's absolute score slightly wrong but in a way
    that never flips a single pair's relative order, or can be hurt by a
    model that nails relative order but is off on scale. BPR instead
    penalizes the model directly for mis-ordering any two items the same
    user saw in the same session, using sign(watch_ratio_i - watch_ratio_j)
    as the ground-truth preference and a logistic loss on the predicted
    score gap:

        L_BPR = -log sigmoid( sign(wr_i - wr_j) * (pred_i - pred_j) )

    averaged over same-session pairs whose true watch-ratios actually
    differ (a tied pair carries no ordering signal). This is added as a
    *small, fixed-weight auxiliary term* on top of the existing
    uncertainty-weighted pointwise losses in `train_ranker` below, not a
    replacement — the pointwise heads are what Problem E and the ORBIT
    scoring formula consume directly, and are already well-tested."""
    n = pred_watch_ratio.shape[0]
    if n < 2:
        return torch.tensor(0.0)
    same_session = session_ids.unsqueeze(0) == session_ids.unsqueeze(1)
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pred_watch_ratio.device), diagonal=1)
    wr_diff = watch_ratio_target.unsqueeze(0) - watch_ratio_target.unsqueeze(1)
    valid = same_session & upper & (wr_diff.abs() > margin_eps)
    if not valid.any():
        return torch.tensor(0.0)

    pred_diff = pred_watch_ratio.unsqueeze(0) - pred_watch_ratio.unsqueeze(1)
    sign = torch.sign(wr_diff)
    pair_losses = -F.logsigmoid(sign * pred_diff)
    return pair_losses[valid].mean()


def train_ranker(
    features: np.ndarray,
    targets: dict[str, np.ndarray],
    epochs: int = 40,
    lr: float = 1e-3,
    seed: int = 1,
    batch_size: int = 256,
    session_ids: np.ndarray | None = None,
    bpr_weight: float = 0.3,
):
    """Mini-batch training, not full-batch, plus early stopping on a
    combined validation score.

    An earlier version trained on the full dataset in one gradient step
    per epoch. In that regime the watch_ratio regression head collapsed
    to predicting the dataset mean for every input (prediction std
    ~0.001 across 200 very different candidates) while the five binary
    heads still trained fine — the shared trunk's updates were being
    dominated by the classification tasks' gradients every single step,
    with no stochasticity to let the regression task's gradient direction
    occasionally win out. Mini-batching (same as
    `orbit/pipeline/train_all.py::train_two_tower_from_logs` already
    does) fixes that.

    It introduces a second, smaller problem: with this little data
    (~10-15k rows), the rare-event binary heads (share, follow, skip)
    start overfitting within ~10-15 epochs even though watch_ratio keeps
    improving slowly — so a single fixed epoch count can't be right for
    both. Early stopping on the mean of all six *raw* validation losses
    (comparable scale: MSE and BCE are both roughly 0-1 here) picks the
    point that's good for the ranker as a whole, and is checked directly
    against this failure mode in
    `tests/test_pipeline.py::test_ranker_avoids_watch_ratio_collapse`.
    """
    torch.manual_seed(seed)
    model = MultiTaskRanker()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    X = torch.tensor(features, dtype=torch.float32)
    T = {k: torch.tensor(v, dtype=torch.float32) for k, v in targets.items()}
    n = X.shape[0]
    split = int(n * 0.85)
    X_tr, X_va = X[:split], X[split:]
    T_tr = {k: v[:split] for k, v in T.items()}
    T_va = {k: v[split:] for k, v in T.items()}

    sess_tr = sess_va = None
    if session_ids is not None:
        sess_t = torch.tensor(session_ids, dtype=torch.long)
        sess_tr, sess_va = sess_t[:split], sess_t[split:]

    # Note: `train_loss`/`val_loss` are the *uncertainty-weighted* objective
    # (Kendall et al.) actually optimized — it includes a `log(sigma)` term
    # per task and can legitimately go negative as the model grows more
    # confident. It is not, by itself, a human-readable "how good is this"
    # number; `val_raw` (per-task MSE/BCE, always >= 0) is what to read for
    # that, and is what the dashboard and eval harness report.
    history = {"train_loss": [], "val_loss": [], "val_raw": [], "task_weights": [], "best_epoch": None, "bpr_loss": [], "val_pairwise_accuracy": []}
    n_train = X_tr.shape[0]
    best_score = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        epoch_losses = []
        epoch_bpr = []
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            opt.zero_grad()
            preds = model(X_tr[idx])
            loss, _ = model.multitask_loss(preds, {k: v[idx] for k, v in T_tr.items()})
            if sess_tr is not None:
                bpr = bpr_pairwise_loss(preds["watch_ratio"], T_tr["watch_ratio"][idx], sess_tr[idx])
                loss = loss + bpr_weight * bpr
                epoch_bpr.append(float(bpr.item()))
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))
        history["train_loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        history["bpr_loss"].append(float(np.mean(epoch_bpr)) if epoch_bpr else 0.0)
        history["task_weights"].append(torch.exp(-model.log_vars).detach().numpy().tolist())

        model.eval()
        with torch.no_grad():
            val_preds = model(X_va)
            val_loss, val_parts = model.multitask_loss(val_preds, T_va)
            if sess_va is not None:
                history["val_pairwise_accuracy"].append(
                    pairwise_ranking_accuracy(val_preds["watch_ratio"], T_va["watch_ratio"], sess_va)
                )
        history["val_loss"].append(float(val_loss.item()))
        history["val_raw"].append(val_parts["raw"])

        combined_score = float(np.mean(list(val_parts["raw"].values())))
        if combined_score < best_score:
            best_score = combined_score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            history["best_epoch"] = epoch

    if best_state is not None:
        model.load_state_dict(best_state)
        # Re-evaluate once more so val_raw/val_loss at the END of history
        # reflect the restored (best) weights, not whatever the last epoch
        # happened to be — callers read history["val_raw"][-1] as "the
        # model's" validation performance.
        model.eval()
        with torch.no_grad():
            val_preds = model(X_va)
            _, val_parts = model.multitask_loss(val_preds, T_va)
            if sess_va is not None:
                history["val_pairwise_accuracy"][-1] = pairwise_ranking_accuracy(
                    val_preds["watch_ratio"], T_va["watch_ratio"], sess_va
                )
        history["val_raw"][-1] = val_parts["raw"]

    return model, history
