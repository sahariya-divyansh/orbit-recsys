"""
ORBIT dashboard — run with:  streamlit run dashboard/app.py

Everything here runs against the zero-cost simulator
(`orbit/data/simulator.py`), so the whole app works offline, with no
API keys and no external data download.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard import diagrams  # noqa: E402
from orbit.data.schema import INTENTS  # noqa: E402
from orbit.data.simulator import ShortVideoWorld, WorldConfig  # noqa: E402
from orbit.embeddings.content_encoder import GatedMultimodalFusion, extract_modalities  # noqa: E402
from orbit.eval.off_policy import run_off_policy_comparison  # noqa: E402
from orbit.eval.offline_eval import run_comparison, split_users  # noqa: E402
from orbit.pipeline.funnel import OrbitFunnel  # noqa: E402
from orbit.ranking.scoring import DEFAULT_WEIGHTS  # noqa: E402

st.set_page_config(page_title="ORBIT — Recommendation Research Dashboard", page_icon="🛰️", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f19; }
    section[data-testid="stSidebar"] { background-color: #0f1521; }
    h1, h2, h3 { color: #e5e7eb; }
    .orbit-badge { display:inline-block; padding:2px 10px; border-radius:999px; background:#1e293b; color:#38bdf8; font-size:0.75rem; margin-right:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Simulating the world and training ORBIT end-to-end (zero-cost, ~15-25s)...")
def build_everything(num_videos: int, num_users: int, num_sessions: int, swipes: int, seed: int):
    world = ShortVideoWorld(WorldConfig(num_videos=num_videos, num_users=num_users, seed=seed))
    train_users, eval_users = split_users(world)
    funnel, diagnostics = OrbitFunnel.build(world, num_sessions=num_sessions, swipes_per_session=swipes, eligible_users=train_users)
    return world, funnel, diagnostics, train_users, eval_users


@st.cache_data(show_spinner="Running ORBIT vs. popularity-baseline comparison...")
def run_eval(_world, _funnel, _eval_users, pool_size, k, probes, warmup, cache_key):
    return run_comparison(_world, _funnel, _eval_users, pool_size=pool_size, k=k, probes=probes, warmup_swipes=warmup)


@st.cache_data(show_spinner="Simulating fresh uniform-logged sessions and estimating off-policy value (IPS / doubly robust)...")
def run_off_policy_eval(_world, _funnel, _eval_users, k, swipes_per_session, n_boot, cache_key):
    return run_off_policy_comparison(_world, _funnel, _eval_users, k=k, swipes_per_session=swipes_per_session, n_boot=n_boot)


with st.sidebar:
    st.title("🛰️ ORBIT")
    st.caption("Online Recommendation engine with Behavioral Intent & Temporal signals")
    st.markdown("---")
    num_videos = st.slider("Catalog size", 300, 4000, 1500, step=100)
    num_users = st.slider("Population size", 100, 1000, 300, step=50)
    num_sessions = st.slider("Training sessions (offline log)", 100, 1500, 700, step=50)
    swipes = st.slider("Swipes per training session", 8, 30, 18)
    seed = st.number_input("World seed", value=7, step=1)
    st.markdown("---")
    st.caption("Everything below runs on a statistically-grounded simulator (see docs/RESEARCH.md) — no external data, no API cost.")

world, funnel, diagnostics, train_users, eval_users = build_everything(num_videos, num_users, num_sessions, swipes, int(seed))

st.title("ORBIT — Recommendation Research Dashboard")
st.caption(
    "A from-scratch short-video recommendation stack: multi-stage retrieval, a multi-task neural ranker, "
    "six research modules, and one transparent scoring formula. Independent research project — not affiliated with, "
    "and does not use any data or code from, Instagram/Meta, TikTok/ByteDance, or any other platform."
)

tab_overview, tab_live, tab_nn, tab_research, tab_eval = st.tabs(
    ["📐 Overview", "▶️ Live Session", "🧠 Neural Networks", "🔬 Research Problems", "📊 Offline Evaluation"]
)

# ---------------------------------------------------------------------- #
with tab_overview:
    st.plotly_chart(diagrams.funnel_diagram(), width="stretch")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Why people keep scrolling")
        st.table(
            {
                "Concept": ["Personalization", "Novelty", "Curiosity", "Infinite scrolling", "Low cognitive effort", "Social validation", "Immediate gratification", "Habit formation"],
                "Explanation": [
                    "Content matches the viewer's interests",
                    "Every swipe introduces something different",
                    "The next video is an unresolved, cheap-to-resolve question",
                    "The interface has few natural stopping points",
                    "Watching another video takes almost no effort",
                    "Likes, comments and shares are social feedback",
                    "Entertainment is available almost instantly",
                    "Repetition turns the behavior automatic",
                ],
            }
        )
        st.info(
            "ORBIT is built to be worth returning to, not just hard to put down. The Q term in the scoring "
            "formula is explicitly discounted by predicted regret (Research Problem E) — a design choice, not an "
            "accident. See docs/RESEARCH.md for the reasoning, including the legal/ethical backdrop "
            "(the March 2026 Social Media Addiction bellwether verdict against Meta and Google)."
        )
    with col2:
        st.subheader("This run, at a glance")
        st.metric("Catalog", f"{len(world.videos):,} videos")
        st.metric("Population", f"{len(world.users):,} users ({sum(u.is_cold_start for u in world.users)} cold-start)")
        st.metric("Two-Tower retrieval backend", funnel.ann_index.backend)
        st.metric("Intent accuracy (held-out)", f"{diagnostics.intent_holdout_accuracy:.0%}", help="Random baseline = 25% (4 intents)")
        st.metric("Satisfaction model AUC", f"{diagnostics.satisfaction_val_auc:.3f}", help="Predicting regret, independent of watch-ratio")

# ---------------------------------------------------------------------- #
with tab_live:
    st.subheader("Step through a live session")
    col_a, col_b, col_c = st.columns([1, 1, 2])
    with col_a:
        user_idx = st.selectbox("User", options=list(range(len(eval_users))), format_func=lambda i: f"user #{eval_users[i].user_id}" + (" (cold-start)" if eval_users[i].is_cold_start else ""))
    with col_b:
        if st.button("🔄 Start new session", width="stretch"):
            st.session_state["session_user"] = eval_users[user_idx]
            gt = funnel.start_session(st.session_state["session_user"])
            st.session_state["session_ground_truth"] = gt
            st.session_state["session_log"] = []
    with col_c:
        if "session_ground_truth" in st.session_state:
            gt = st.session_state["session_ground_truth"]
            st.markdown(
                f'<span class="orbit-badge">true intent: {gt["intent"]}</span>'
                f'<span class="orbit-badge">mood shift: {"yes -> cat " + str(gt["mood_category"]) if gt["mood_category"] is not None else "none"}</span>',
                unsafe_allow_html=True,
            )

    if "session_user" not in st.session_state:
        st.warning("Click **Start new session** to begin.")
    else:
        user = st.session_state["session_user"]
        if st.button("▶️ Next swipe", type="primary"):
            ranked, live_diag = funnel.recommend(user, k=5)
            top_video, top_breakdown = ranked[0]
            interaction = world.interact(
                user, top_video, session_id=1, session_position=len(st.session_state["session_log"]),
                intent=st.session_state["session_ground_truth"]["intent"],
            )
            funnel.record_feedback(user, top_video, interaction)
            st.session_state["session_log"].append((top_video, top_breakdown, interaction, live_diag))

        if st.session_state["session_log"]:
            video, breakdown, interaction, live_diag = st.session_state["session_log"][-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Watch ratio", f"{interaction.watch_ratio:.2f}")
            c2.metric("Liked / Shared", f"{'👍' if interaction.liked else '—'} / {'🔁' if interaction.shared else '—'}")
            c3.metric("Cold-start arm", str(live_diag.get("cold_start_arm")) if live_diag.get("is_cold_start") else "warm (full model)")

            col_x, col_y = st.columns(2)
            with col_x:
                st.plotly_chart(diagrams.score_breakdown_waterfall(breakdown), width="stretch")
            with col_y:
                st.plotly_chart(diagrams.intent_radar(live_diag["intent_probs"]), width="stretch")
                st.caption(f"Drift blend weight (Research Problem A): **{live_diag['drift_weight']:.2f}** — 0 = pure long-term profile, 1 = fully trusting this session's signal")

            st.subheader("Session so far")
            st.dataframe(
                {
                    "swipe": list(range(1, len(st.session_state["session_log"]) + 1)),
                    "video_id": [v.video_id for v, _, _, _ in st.session_state["session_log"]],
                    "category": [v.category for v, _, _, _ in st.session_state["session_log"]],
                    "watch_ratio": [round(i.watch_ratio, 2) for _, _, i, _ in st.session_state["session_log"]],
                    "liked": [i.liked for _, _, i, _ in st.session_state["session_log"]],
                    "skipped_early": [i.skipped_early for _, _, i, _ in st.session_state["session_log"]],
                    "orbit_score": [round(b.total, 3) for _, b, _, _ in st.session_state["session_log"]],
                },
                width="stretch",
            )

            if len(st.session_state["session_log"]) >= 2:
                weights_hist = np.array([1.0] * len(st.session_state["session_log"]))  # recency display only
                cats = [v.category for v, _, _, _ in st.session_state["session_log"][-10:]]
                attn = np.linspace(0.3, 1.0, len(cats))  # illustrative recency weighting, see interest_adapter.py
                st.plotly_chart(diagrams.attention_heatmap(attn, cats), width="stretch")

# ---------------------------------------------------------------------- #
with tab_nn:
    st.subheader("Multi-Task Ranker")
    st.plotly_chart(diagrams.ranker_architecture_diagram(), width="stretch")
    st.caption(
        "Task loss weights are *learned* (homoscedastic uncertainty weighting, Kendall et al. 2018) — "
        f"final raw validation losses: {', '.join(f'{k}={v:.3f}' for k, v in diagnostics.ranker_raw_val_losses.items())}"
    )

    st.subheader("Gated Multimodal Fusion (Research Problem D)")
    rng = np.random.default_rng(0)
    sample_video = world.videos[0]
    mods = extract_modalities(sample_video, rng)
    fusion = GatedMultimodalFusion()
    import torch

    with torch.no_grad():
        _, gate_w = fusion(mods["visual"].unsqueeze(0), mods["audio"].unsqueeze(0), mods["text"].unsqueeze(0))
    st.plotly_chart(diagrams.gate_weights_bar(gate_w.squeeze(0).numpy()), width="stretch")
    st.caption("Untrained fusion head shown for architecture illustration — see `orbit/embeddings/content_encoder.py` for the contrastive training objective that teaches it to trust each modality correctly.")

    st.subheader("Cold-start bandit (Research Problem F)")
    sample_bandit_user = next((u for u in world.users if u.is_cold_start), world.users[0])
    arm = funnel.cold_start.explore_cluster(sample_bandit_user.user_id)
    bandit = funnel.cold_start.bandits[sample_bandit_user.user_id]
    st.bar_chart({"posterior mean engagement": bandit.posterior_means()})
    st.caption(f"Thompson Sampling over {len(world.cluster_centers)} behavioral-cluster arms. Arm just sampled for a fresh cold-start user: **{arm}**.")

# ---------------------------------------------------------------------- #
with tab_research:
    st.subheader("Six research problems")
    problems = [
        ("A", "Real-time interest adaptation", "JS-divergence drift detector + session self-attention encoder", "orbit/modules/interest_adapter.py", f"last session drift weight: see Live Session tab"),
        ("B", "Intent-aware recommendations", "GMM over behavioral features, calibrated with a held-out labeled slice", "orbit/modules/intent_classifier.py", f"held-out accuracy: {diagnostics.intent_holdout_accuracy:.0%} (random = 25%)"),
        ("C", "Repetition detection", "Recency-weighted cosine similarity + Maximal Marginal Relevance re-ranking", "orbit/modules/repetition_guard.py", "wired into the R and D terms of S(u,v)"),
        ("D", "Multimodal understanding", "Gated fusion of visual/audio/text vectors, contrastively trained on near-duplicate groups", "orbit/embeddings/content_encoder.py", "see Neural Networks tab"),
        ("E", "Long-term satisfaction prediction", "MLP predicting P(regret) from rolling engagement — decoupled from watch-ratio by construction", "orbit/modules/satisfaction_model.py", f"held-out AUC: {diagnostics.satisfaction_val_auc:.3f} (random = 0.5)"),
        ("F", "Cold-start intelligence", "K-means behavioral clusters + Thompson Sampling bandit over them", "orbit/modules/cold_start.py", "see Neural Networks tab"),
    ]
    for letter, title, method, path, result in problems:
        with st.expander(f"**{letter}. {title}**", expanded=False):
            st.write(f"**Method:** {method}")
            st.code(path, language="text")
            st.write(f"**Measured result:** {result}")

# ---------------------------------------------------------------------- #
with tab_eval:
    st.subheader("ORBIT vs. a popularity-only baseline")
    st.caption(
        "Relevance ground truth comes from the simulator's oracle (averaged over repeated stochastic probes), "
        "evaluated on users held out from training, after a short warm-up — see docs/RESEARCH.md for why a "
        "cold, zero-signal comparison would be unfair to *any* personalized method."
    )
    pool_size = st.slider("Candidate pool size per eval user", 40, 300, 120, step=10)
    k = st.slider("k (top-k recommended)", 5, 20, 10)
    if st.button("▶️ Run comparison", type="primary"):
        results = run_eval(world, funnel, eval_users, pool_size, k, 3, 5, cache_key=f"{num_videos}-{num_users}-{seed}-{pool_size}-{k}")
        cols = st.columns(4)
        cols[0].plotly_chart(diagrams.comparison_bar(results, "mean_ndcg_at_10", f"NDCG@{k}"), width="stretch")
        cols[1].plotly_chart(diagrams.comparison_bar(results, "mean_recall_at_10", f"Recall@{k}"), width="stretch")
        cols[2].plotly_chart(diagrams.comparison_bar(results, "mean_category_entropy", "Category diversity (entropy)"), width="stretch")
        cols[3].plotly_chart(diagrams.comparison_bar(results, "exposure_gini", "Exposure inequality (Gini, lower=fairer)"), width="stretch")

    st.markdown("---")
    st.subheader("Bayesian weight tuning (Optuna)")
    st.caption("Re-fits the six S(u,v) weights against a validation slice using Tree-structured Parzen Estimation, instead of leaving them hand-picked.")
    n_trials = st.slider("Trials", 10, 60, 25)
    if st.button("🎯 Tune weights now"):
        from orbit.eval.weight_tuning import tune_weights

        t0 = time.time()
        best_params, best_value, _ = tune_weights(world, funnel, eval_users[: min(20, len(eval_users))], n_trials=n_trials)
        st.success(f"Done in {time.time() - t0:.1f}s — best validation objective: {best_value:.4f}")
        col_default, col_tuned = st.columns(2)
        col_default.json(DEFAULT_WEIGHTS)
        col_tuned.json({k: round(v, 3) for k, v in best_params.items()})

    st.markdown("---")
    st.subheader("Off-policy (counterfactual) evaluation")
    st.caption(
        "The comparison above needs the simulator's oracle to grade relevance — honest here *because* this is a "
        "simulator, but a real system has no oracle. This section instead uses only the fact that training logs "
        "come from a **known** (literally uniform-random) logging policy to estimate ORBIT's value with "
        "Inverse Propensity Scoring and a Doubly-Robust estimator (Li et al. 2011 / Dudik et al. 2011) — the "
        "actual method a real team would reach for. See docs/RESEARCH.md for why matches are rare (and CIs wide) "
        "at this catalog size, and why doubly-robust fixes that."
    )
    op_users = st.slider("Eval users to simulate", 5, 40, 15)
    op_swipes = st.slider("Swipes per simulated session", 4, 20, 8)
    if st.button("📡 Run off-policy evaluation"):
        op_result = run_off_policy_eval(
            world, funnel, eval_users[:op_users], k=10, swipes_per_session=op_swipes, n_boot=500,
            cache_key=f"{num_videos}-{num_users}-{seed}-{op_users}-{op_swipes}",
        )
        results = [op_result["popularity_ips"], op_result["orbit_ips"], op_result["orbit_doubly_robust"]]
        st.plotly_chart(diagrams.off_policy_bar(op_result["naive_logging_policy_value"], results), width="stretch")
        cols = st.columns(4)
        cols[0].metric("Catalog size (N)", op_result["catalog_size"])
        cols[1].metric("Swipes simulated", op_result["n_swipes"])
        cols[2].metric("Match propensity (k/N)", f"{10/op_result['catalog_size']:.2%}")
        cols[3].metric("ORBIT matches", op_result["orbit_ips"].n_matched)
