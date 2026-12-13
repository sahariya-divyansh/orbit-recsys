from orbit.eval.offline_eval import run_comparison


def test_funnel_build_produces_sane_diagnostics(trained_funnel):
    _, _, diagnostics, _, _ = trained_funnel
    assert diagnostics.two_tower_positive_pairs > 0
    assert diagnostics.ranker_rows > 0
    assert 0.0 <= diagnostics.satisfaction_val_auc <= 1.0
    assert 0.0 <= diagnostics.intent_holdout_accuracy <= 1.0


def test_recommend_returns_k_ranked_candidates(trained_funnel):
    world, funnel, _, _, eval_users = trained_funnel
    user = eval_users[0]
    funnel.start_session(user)
    ranked, diag = funnel.recommend(user, k=5, retrieval_k=80)
    assert len(ranked) == 5
    assert "intent_probs" in diag
    assert "drift_weight" in diag


def test_record_feedback_updates_session_history(trained_funnel):
    world, funnel, _, _, eval_users = trained_funnel
    user = eval_users[1]
    funnel.start_session(user)
    ranked, _ = funnel.recommend(user, k=3, retrieval_k=50)
    video, _ = ranked[0]
    interaction = world.interact(user, video, session_id=1, session_position=0, intent="discover")
    funnel.record_feedback(user, video, interaction)
    state = funnel.sessions[user.user_id]
    assert video.video_id in state.history_video_ids
    assert len(state.watch_ratios) == 1


def test_recommend_never_repeats_an_already_watched_video(trained_funnel):
    """Regression test: a soft repetition penalty (the R term in
    orbit/ranking/scoring.py) was not enough to stop ORBIT from
    recommending the *exact same* video_id twice in one session when its
    interest/context match was strong enough — caught by
    scripts/run_demo.py. Fixed with a hard filter in
    OrbitFunnel.rank_candidates against the session's own watch history."""
    world, funnel, _, _, eval_users = trained_funnel
    user = eval_users[3]
    gt = funnel.start_session(user)
    seen_ids = []
    for step in range(15):
        ranked, _ = funnel.recommend(user, k=5, retrieval_k=60)
        video, _ = ranked[0]
        assert video.video_id not in seen_ids, f"video {video.video_id} recommended twice in one session"
        seen_ids.append(video.video_id)
        interaction = world.interact(user, video, session_id=1, session_position=step, intent=gt["intent"])
        funnel.record_feedback(user, video, interaction)


def test_a_full_ten_swipe_session_runs_without_error(trained_funnel):
    world, funnel, _, _, eval_users = trained_funnel
    user = eval_users[2]
    gt = funnel.start_session(user)
    for step in range(10):
        ranked, _ = funnel.recommend(user, k=5, retrieval_k=80)
        video, _ = ranked[0]
        interaction = world.interact(user, video, session_id=1, session_position=step, intent=gt["intent"])
        funnel.record_feedback(user, video, interaction)
    assert len(funnel.sessions[user.user_id].watch_ratios) == 10


def test_orbit_beats_popularity_baseline_on_ndcg(trained_funnel):
    """Regression test: an earlier version of the eval harness scored a
    fixed, intent-mismatched oracle against a cold (zero-signal) session
    and found ORBIT losing to a plain popularity baseline. That was a
    bug in the *evaluation*, not evidence personalization doesn't help —
    fixed by matching the oracle's intent to the session's true intent
    and giving every method a short warm-up. This test pins the fix."""
    world, funnel, _, _, eval_users = trained_funnel
    results = run_comparison(world, funnel, eval_users[:20], pool_size=80, k=10, probes=2, warmup_swipes=5)
    by_method = {r.method: r for r in results}
    assert by_method["orbit"].mean_ndcg_at_10 > by_method["popularity"].mean_ndcg_at_10
    assert by_method["orbit"].mean_recall_at_10 > by_method["popularity"].mean_recall_at_10
