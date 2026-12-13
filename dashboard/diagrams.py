"""
Plotly figure builders for the dashboard. Kept separate from app.py so the
visualization code doesn't drown out the (more important) pipeline code
it's visualizing. Dark theme throughout to match the rest of the app.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

BG = "#0b0f19"
PANEL = "#121826"
GRID = "#1f2937"
TEXT = "#e5e7eb"
MUTED = "#94a3b8"
ACCENT = {
    "I": "#38bdf8",
    "Q": "#34d399",
    "C": "#a78bfa",
    "N": "#fbbf24",
    "D": "#f472b6",
    "R": "#f87171",
}


def _base_layout(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=16)),
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT, family="Inter, system-ui, sans-serif"),
        height=height,
        margin=dict(l=30, r=30, t=50, b=30),
    )
    return fig


def funnel_diagram() -> go.Figure:
    stages = [
        ("Retrieval", "Two-Tower + FAISS ANN\n(~1,500 videos -> ~200 candidates)", 0),
        ("Context Inference", "A: Interest drift (JSD + attention)\nB: Intent (GMM, 4 archetypes)", 1),
        ("Scoring", "Multi-task ranker + Satisfaction net\nS(u,v) = 0.30I+0.25Q+0.20C+0.15N+0.10D-0.20R", 2),
        ("Re-rank", "C: Repetition guard + MMR diversity\n(D & R terms assembled greedily)", 3),
    ]
    fig = go.Figure()
    box_w, gap = 2.2, 0.35
    for name, desc, i in stages:
        x0 = i * (box_w + gap)
        fig.add_shape(
            type="rect", x0=x0, x1=x0 + box_w, y0=0, y1=1.4,
            line=dict(color="#334155", width=1.5), fillcolor="#1e293b", layer="below",
        )
        fig.add_annotation(x=x0 + box_w / 2, y=1.15, text=f"<b>{name}</b>", showarrow=False, font=dict(size=14, color="#38bdf8"))
        fig.add_annotation(x=x0 + box_w / 2, y=0.55, text=desc.replace("\n", "<br>"), showarrow=False, font=dict(size=10.5, color=MUTED))
        if i < len(stages) - 1:
            fig.add_annotation(
                x=x0 + box_w + gap / 2, y=0.7, ax=x0 + box_w, ay=0.7,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.2, arrowcolor="#64748b",
            )
    fig.update_xaxes(visible=False, range=[-0.3, 4 * (box_w + gap)])
    fig.update_yaxes(visible=False, range=[-0.1, 1.6])
    return _base_layout(fig, "The ORBIT Funnel", height=260)


def ranker_architecture_diagram(task_weights: list[float] | None = None) -> go.Figure:
    tasks = ["watch_ratio", "like", "share", "comment", "follow", "skip"]
    fig = go.Figure()

    # Input -> trunk layers
    layer_names = ["Input\n(161-d)", "Dense 256\n+LayerNorm+ReLU", "Dense 128\n+LayerNorm+ReLU", "Dense 64\n+LayerNorm+ReLU"]
    xs = np.linspace(0, 6, len(layer_names))
    for x, name in zip(xs, layer_names):
        fig.add_shape(type="rect", x0=x - 0.55, x1=x + 0.55, y0=2.6, y1=3.6, line=dict(color="#334155"), fillcolor="#1e293b")
        fig.add_annotation(x=x, y=3.1, text=name.replace("\n", "<br>"), showarrow=False, font=dict(size=9.5, color=TEXT))
        if x > 0:
            fig.add_annotation(x=x - 0.55, y=3.1, ax=x - 1.45, ay=3.1, showarrow=True, arrowhead=2, arrowcolor="#64748b")

    # Fan out to 6 heads
    head_xs = np.linspace(-0.5, 6.5, len(tasks))
    for i, (hx, task) in enumerate(zip(head_xs, tasks)):
        w = task_weights[i] if task_weights else 1.0
        fig.add_shape(type="rect", x0=hx - 0.5, x1=hx + 0.5, y0=0.3, y1=1.1, line=dict(color="#334155"), fillcolor="#0f172a")
        fig.add_annotation(x=hx, y=0.7, text=f"head: {task}<br>weight≈{w:.2f}", showarrow=False, font=dict(size=9, color="#fbbf24"))
        fig.add_annotation(x=hx, y=1.1, ax=xs[-1], ay=2.6, showarrow=True, arrowhead=2, arrowcolor="#475569", arrowwidth=1)

    fig.update_xaxes(visible=False, range=[-1.3, 7.3])
    fig.update_yaxes(visible=False, range=[0, 4])
    return _base_layout(fig, "Multi-Task Ranker — shared trunk, 6 heads, uncertainty-weighted loss", height=380)


def attention_heatmap(weights: np.ndarray, categories: list[int]) -> go.Figure:
    labels = [f"cat {c}" for c in categories]
    fig = go.Figure(
        data=go.Heatmap(
            z=[weights], x=labels, y=["attention"], colorscale="Viridis", showscale=True, zmin=0,
        )
    )
    return _base_layout(fig, "Session Attention Encoder — weight per recently watched video", height=220)


def gate_weights_bar(gate_weights: np.ndarray) -> go.Figure:
    labels = ["visual", "audio", "text"]
    fig = go.Figure(go.Bar(x=labels, y=gate_weights, marker_color=["#38bdf8", "#f472b6", "#fbbf24"]))
    fig.update_yaxes(range=[0, 1], title="gate weight")
    return _base_layout(fig, "Gated Multimodal Fusion — per-modality trust for this video", height=300)


def score_breakdown_waterfall(breakdown) -> go.Figure:
    terms = ["I", "Q", "C", "N", "D", "R"]
    contributions = [
        breakdown.weights["I"] * breakdown.I,
        breakdown.weights["Q"] * breakdown.Q,
        breakdown.weights["C"] * breakdown.C,
        breakdown.weights["N"] * breakdown.N,
        breakdown.weights["D"] * breakdown.D,
        -breakdown.weights["R"] * breakdown.R,
    ]
    fig = go.Figure(
        go.Waterfall(
            x=terms,
            y=contributions,
            measure=["relative"] * 6,
            connector=dict(line=dict(color=GRID)),
            increasing=dict(marker=dict(color="#34d399")),
            decreasing=dict(marker=dict(color="#f87171")),
            text=[f"{c:+.3f}" for c in contributions],
            textposition="outside",
        )
    )
    fig.add_annotation(x=5.5, y=breakdown.total, text=f"<b>S(u,v) = {breakdown.total:.3f}</b>", showarrow=False, font=dict(color="#38bdf8", size=13))
    return _base_layout(fig, "ORBIT score breakdown for this candidate", height=360)


def intent_radar(intent_probs: dict) -> go.Figure:
    categories = list(intent_probs.keys())
    values = list(intent_probs.values())
    fig = go.Figure(
        go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]], fill="toself", line_color="#a78bfa")
    )
    fig.update_polars(radialaxis=dict(visible=True, range=[0, 1], gridcolor=GRID), angularaxis=dict(gridcolor=GRID))
    return _base_layout(fig, "Inferred session intent (Research Problem B)", height=360)


def training_curve(values: list[float], title: str, color: str = "#38bdf8") -> go.Figure:
    fig = go.Figure(go.Scatter(y=values, mode="lines", line=dict(color=color, width=2)))
    return _base_layout(fig, title, height=260)


def comparison_bar(results, metric: str, title: str) -> go.Figure:
    methods = [r.method for r in results]
    values = [getattr(r, metric) for r in results]
    colors = ["#38bdf8" if m == "orbit" else "#64748b" for m in methods]
    fig = go.Figure(go.Bar(x=methods, y=values, marker_color=colors, text=[f"{v:.3f}" for v in values], textposition="outside"))
    return _base_layout(fig, title, height=320)


def off_policy_bar(naive_value: float, results: list, title: str = "Off-policy value estimate (IPS / doubly robust)") -> go.Figure:
    """One bar per estimator, with a 95% bootstrap confidence interval as
    an error bar, plus a reference line for the raw logging policy's own
    average — the floor any of these should clear."""
    labels = [r.method for r in results]
    points = [r.point for r in results]
    err_plus = [max(0.0, r.ci_high - r.point) for r in results]
    err_minus = [max(0.0, r.point - r.ci_low) for r in results]
    colors = ["#34d399" if "doubly robust" in m else ("#38bdf8" if "ORBIT" in m else "#64748b") for m in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=points,
            marker_color=colors,
            error_y=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color=MUTED),
            text=[f"{p:.3f}" for p in points],
            textposition="outside",
        )
    )
    fig.add_hline(y=naive_value, line_dash="dot", line_color=MUTED, annotation_text="logging policy (uniform random)", annotation_font_color=MUTED)
    return _base_layout(fig, title, height=380)
