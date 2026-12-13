#!/usr/bin/env python3
"""
End-to-end CLI demo — zero network, zero API cost, ~30 seconds on a laptop.

    python scripts/run_demo.py

Builds a simulated world, trains every ORBIT component against it, runs
ORBIT vs. a popularity baseline on held-out users, then steps through one
live session so you can see the per-candidate score breakdown a real
request would produce.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from orbit.data.simulator import ShortVideoWorld, WorldConfig
from orbit.eval.off_policy import run_off_policy_comparison
from orbit.eval.offline_eval import run_comparison, split_users
from orbit.pipeline.funnel import OrbitFunnel

console = Console(width=130)  # explicit width so piped/CI output doesn't truncate to a narrow default


def main():
    console.print(Panel.fit("[bold cyan]ORBIT[/bold cyan] — Online Recommendation engine with Behavioral Intent & Temporal signals", border_style="cyan"))

    t0 = time.time()
    world = ShortVideoWorld(WorldConfig(num_videos=1500, num_users=300))
    train_users, eval_users = split_users(world)
    console.print(f"[dim]Simulated world: {len(world.videos)} videos, {len(world.users)} users "
                  f"({sum(u.is_cold_start for u in world.users)} cold-start) — {time.time()-t0:.2f}s[/dim]")

    t0 = time.time()
    with console.status("Training two-tower retrieval, multi-task ranker, satisfaction net, intent model..."):
        funnel, diagnostics = OrbitFunnel.build(world, num_sessions=700, swipes_per_session=18, eligible_users=train_users)
    console.print(f"[dim]Training complete in {time.time()-t0:.2f}s[/dim]\n")

    diag_table = Table(title="Training diagnostics", show_header=True, header_style="bold magenta")
    diag_table.add_column("Component")
    diag_table.add_column("Metric", justify="right")
    diag_table.add_row("Two-Tower retrieval", f"final in-batch loss = {diagnostics.two_tower_final_loss:.3f} ({diagnostics.two_tower_positive_pairs} positive pairs)")
    diag_table.add_row("Multi-Task Ranker", f"watch-ratio val MSE = {diagnostics.ranker_watch_ratio_val_mse:.4f}")
    diag_table.add_row("Satisfaction Net (Problem E)", f"held-out AUC = {diagnostics.satisfaction_val_auc:.3f} (random = 0.500)")
    diag_table.add_row("Intent Model (Problem B)", f"held-out accuracy = {diagnostics.intent_holdout_accuracy:.0%} (random = 25%)")
    console.print(diag_table)

    console.print("\n[bold]Offline evaluation: ORBIT vs. popularity baseline[/bold] (held-out users, after a 5-swipe warm-up)")
    with console.status("Running comparison..."):
        results = run_comparison(world, funnel, eval_users, pool_size=120, k=10, probes=3, warmup_swipes=5)

    cmp_table = Table(show_header=True, header_style="bold magenta")
    cmp_table.add_column("Method")
    cmp_table.add_column("NDCG@10", justify="right")
    cmp_table.add_column("Recall@10", justify="right")
    cmp_table.add_column("Category entropy", justify="right")
    cmp_table.add_column("Exposure Gini", justify="right")
    for r in results:
        style = "bold green" if r.method == "orbit" else "dim"
        cmp_table.add_row(f"[{style}]{r.method}[/{style}]", f"{r.mean_ndcg_at_10:.3f}", f"{r.mean_recall_at_10:.3f}", f"{r.mean_category_entropy:.3f}", f"{r.exposure_gini:.3f}")
    console.print(cmp_table)

    console.print("\n[bold]Off-policy (counterfactual) evaluation[/bold] — IPS / doubly-robust, no oracle involved, "
                  "known-uniform logging propensities only (a slice of held-out users, kept small since this scores "
                  "every single swipe through the full funnel)")
    with console.status("Simulating fresh uniform-logged sessions and estimating policy value..."):
        op_result = run_off_policy_comparison(world, funnel, eval_users[:15], k=10, swipes_per_session=8, n_boot=500)

    op_table = Table(show_header=True, header_style="bold magenta")
    op_table.add_column("Estimator")
    op_table.add_column("Point", justify="right")
    op_table.add_column("95% CI", justify="right")
    op_table.add_column("# matched / # swipes", justify="right")
    op_table.add_row("[dim]logging policy (uniform random)[/dim]", f"{op_result['naive_logging_policy_value']:.3f}", "[dim]—[/dim]", f"[dim]{op_result['n_swipes']} / {op_result['n_swipes']}[/dim]")
    for key in ("popularity_ips", "orbit_ips", "orbit_doubly_robust"):
        r = op_result[key]
        style = "bold green" if key == "orbit_doubly_robust" else ("green" if key == "orbit_ips" else "dim")
        op_table.add_row(f"[{style}]{r.method}[/{style}]", f"{r.point:.3f}", f"[{r.ci_low:.3f}, {r.ci_high:.3f}]", f"{r.n_matched} / {r.n_swipes}")
    console.print(op_table)
    console.print(f"[dim]catalog size N={op_result['catalog_size']}, k={op_result['k']} -> match propensity "
                  f"= k/N = {op_result['k']/op_result['catalog_size']:.1%} per swipe, which is why plain IPS's CI "
                  f"is much wider than doubly-robust's — see docs/RESEARCH.md.[/dim]\n")

    console.print("[bold]Live session walkthrough[/bold] (one held-out user, 8 swipes)")
    user = eval_users[0]
    ground_truth = funnel.start_session(user)
    console.print(f"[dim]Session ground truth — true intent: {ground_truth['intent']}, "
                  f"mood shift: {'category ' + str(ground_truth['mood_category']) if ground_truth['mood_category'] is not None else 'none'}[/dim]\n")

    session_table = Table(show_header=True, header_style="bold magenta")
    for col in ("swipe", "video_id", "category", "ORBIT score", "I", "Q", "C", "N", "D", "R", "watch_ratio", "liked", "skipped"):
        session_table.add_column(col, justify="right" if col not in ("liked", "skipped") else "center")

    for step in range(8):
        ranked, live_diag = funnel.recommend(user, k=5)
        video, breakdown = ranked[0]
        interaction = world.interact(user, video, session_id=1, session_position=step, intent=ground_truth["intent"])
        funnel.record_feedback(user, video, interaction)
        session_table.add_row(
            str(step + 1), str(video.video_id), str(video.category), f"{breakdown.total:.3f}",
            f"{breakdown.I:.2f}", f"{breakdown.Q:.2f}", f"{breakdown.C:.2f}", f"{breakdown.N:.2f}",
            f"{breakdown.D:.2f}", f"{breakdown.R:.2f}", f"{interaction.watch_ratio:.2f}",
            "👍" if interaction.liked else "", "✂️" if interaction.skipped_early else "",
        )
    console.print(session_table)
    console.print("\n[dim]Full architecture + all six research modules: see docs/ARCHITECTURE.md and docs/RESEARCH.md.[/dim]")
    console.print("[dim]Interactive dashboard: streamlit run dashboard/app.py[/dim]")


if __name__ == "__main__":
    main()
