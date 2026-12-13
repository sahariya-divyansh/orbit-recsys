"""
Renders a stylized diagram of ORBIT's multi-task ranker — not a stock
illustration. It trains the real model on simulated logs, pulls the actual
`nn.Linear` weight matrices out of the trained network, subsamples each
layer down to a legible number of neurons for drawing, and uses each
drawn edge's real |weight| to set its brightness: the brightest streaks
in the output image are the strongest connections this specific training
run actually learned, not decoration.

Usage:
    python scripts/render_network_art.py [--out assets/network_art.png] [--seed 7]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orbit.data.simulator import ShortVideoWorld, WorldConfig
from orbit.pipeline.train_all import simulate_training_logs, train_ranker_from_logs
from orbit.ranking.multitask_ranker import TASKS

BG = "#070b16"
CYAN = "#38bdf8"
GREEN = "#34d399"
PINK = "#f472b6"
MUTED = "#64748b"
TEXT = "#e5e7eb"

DISPLAY_SIZES = [20, 18, 14, 11, len(TASKS)]  # input, hidden1, hidden2, hidden3, output heads
LAYER_LABELS_TOP = ["Input", "Hidden 1", "Hidden 2", "Hidden 3", "Output"]


def sample_indices(n_real: int, n_display: int) -> np.ndarray:
    if n_display >= n_real:
        return np.arange(n_real)
    idx = sorted(set(np.round(np.linspace(0, n_real - 1, n_display)).astype(int).tolist()))
    pool = [i for i in range(n_real) if i not in idx]
    pos = 0
    while len(idx) < n_display and pos < len(pool):
        idx = sorted(set(idx) | {pool[pos]})
        pos += 1
    return np.array(idx[:n_display])


def layer_y_positions(n: int) -> np.ndarray:
    if n == 1:
        return np.array([0.0])
    return np.linspace(-1, 1, n)


def build_layout(weight_matrices: list[np.ndarray]):
    """weight_matrices[i] has shape (out_features, in_features) for the
    connection between drawn layer i and drawn layer i+1."""
    real_sizes = [weight_matrices[0].shape[1]] + [w.shape[0] for w in weight_matrices]
    display_sizes = DISPLAY_SIZES
    sampled_idx = [sample_indices(real, disp) for real, disp in zip(real_sizes, display_sizes)]
    positions = [layer_y_positions(len(idx)) for idx in sampled_idx]
    return real_sizes, sampled_idx, positions


def render(out_path: Path, seed: int = 7) -> dict:
    world = ShortVideoWorld(WorldConfig(num_videos=600, num_users=150, seed=seed))
    logs = simulate_training_logs(world, num_sessions=220, swipes_per_session=14, seed=seed)
    model, history, n_rows = train_ranker_from_logs(world, logs, epochs=35)

    trunk_linears = [m for m in model.trunk if hasattr(m, "weight") and m.weight.dim() == 2]
    head_modules = [model.head_watch_ratio, model.head_like, model.head_share, model.head_comment, model.head_follow, model.head_skip]
    weight_matrices = [lin.weight.detach().numpy() for lin in trunk_linears]
    head_stack = np.concatenate([h.weight.detach().numpy() for h in head_modules], axis=0)  # (6, 64)
    weight_matrices.append(head_stack)

    total_params = sum(w.size for w in weight_matrices) + sum(h.bias.numel() for h in head_modules)
    real_sizes, sampled_idx, positions = build_layout(weight_matrices)

    fig, ax = plt.subplots(figsize=(16, 9), dpi=170)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(-0.4, len(real_sizes) - 0.6)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")

    xs = list(range(len(real_sizes)))

    # --- edges ---
    for layer in range(len(weight_matrices)):
        W = weight_matrices[layer]
        in_idx, out_idx = sampled_idx[layer], sampled_idx[layer + 1]
        y_in, y_out = positions[layer], positions[layer + 1]
        sub = W[np.ix_(out_idx, in_idx)]
        mag = np.abs(sub)
        scale = np.percentile(mag, 95) + 1e-9
        norm = np.clip(mag / scale, 0, 1)

        segs, colors, widths = [], [], []
        for i in range(len(in_idx)):
            for j in range(len(out_idx)):
                segs.append([(xs[layer], y_in[i]), (xs[layer + 1], y_out[j])])
                c = CYAN if sub[j, i] >= 0 else PINK
                colors.append(c)
                widths.append(norm[j, i])
        widths = np.array(widths)

        # dim base layer (every connection, faint)
        base_lc = LineCollection(segs, colors=colors, linewidths=0.25 + 0.3 * widths, alpha=0.05 + 0.10 * widths)
        ax.add_collection(base_lc)

        # glow layer: only the strongest ~12% of connections, drawn with
        # several additive passes of growing width / shrinking alpha
        threshold = np.percentile(widths, 88)
        bright = widths >= threshold
        if bright.any():
            bright_segs = [s for s, b in zip(segs, bright) if b]
            bright_colors = [c for c, b in zip(colors, bright) if b]
            bright_w = widths[bright]
            for lw_mult, alpha in [(7.0, 0.035), (4.0, 0.08), (2.0, 0.18), (0.8, 0.55)]:
                lc = LineCollection(
                    bright_segs,
                    colors=bright_colors,
                    linewidths=lw_mult * bright_w,
                    alpha=alpha,
                )
                ax.add_collection(lc)

    # --- nodes ---
    node_colors = [MUTED, CYAN, CYAN, CYAN, GREEN]
    for layer, (idx, ys, color) in enumerate(zip(sampled_idx, positions, node_colors)):
        x = np.full(len(ys), xs[layer])
        for size, alpha in [(900, 0.05), (450, 0.10), (180, 0.22)]:
            ax.scatter(x, ys, s=size, color=color, alpha=alpha, linewidths=0)
        ax.scatter(x, ys, s=55, color=color, alpha=0.95, edgecolors=BG, linewidths=1.2, zorder=5)

        ax.text(
            xs[layer], 1.30, f"{LAYER_LABELS_TOP[layer]}\n{real_sizes[layer]} units",
            ha="center", va="bottom", color=TEXT, fontsize=11, fontweight="bold" if layer in (0, 4) else "normal",
        )

    for j, task in enumerate(TASKS):
        ax.text(xs[-1] + 0.18, positions[-1][j], task, ha="left", va="center", color=TEXT, fontsize=10)

    ax.text(
        (len(real_sizes) - 1) / 2, -1.33,
        f"Multi-task ranker, trained in this run · {total_params:,} learned parameters · "
        f"edge brightness ∝ |weight| of the actual trained network (not illustrative)",
        ha="center", va="top", color=MUTED, fontsize=9.5,
    )
    ax.set_title("ORBIT — Multi-Task Ranker", color=TEXT, fontsize=20, fontweight="bold", pad=28, loc="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return {"total_params": total_params, "rows_trained_on": n_rows, "val_raw": history["val_raw"][-1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="assets/network_art.png")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    stats = render(Path(args.out), seed=args.seed)
    print(f"Wrote {args.out}")
    print(stats)
