import numpy as np

from orbit.eval.off_policy import (
    OffPolicyRow,
    bootstrap_ci_by_user,
    doubly_robust_value,
    ips_value,
    naive_logged_value,
    popularity_ips_value,
    run_off_policy_comparison,
    simulate_offpolicy_logs,
)


def _row(matched=False, matched_pop=False, r=0.0, r_hat_logged=0.0, r_hat_topk=0.0):
    return OffPolicyRow(
        matched=matched, matched_popularity=matched_pop,
        reward_logged=r, reward_hat_logged=r_hat_logged, reward_hat_topk_mean=r_hat_topk,
    )


def test_ips_value_matches_hand_computed_example():
    """4 logged swipes, catalog N=100, policy top-k=10 -> propensity 0.1.
    Only matched rows contribute, each reweighted by 1/propensity=10."""
    rows = [
        _row(matched=True, r=0.8),
        _row(matched=False, r=0.9),  # discarded entirely by IPS
        _row(matched=True, r=0.2),
        _row(matched=False, r=0.1),  # discarded entirely by IPS
    ]
    expected = (0.8 * 10 + 0 + 0.2 * 10 + 0) / 4
    assert abs(ips_value(rows, catalog_n=100, k=10) - expected) < 1e-9


def test_naive_logged_value_is_plain_mean_of_observed_rewards():
    rows = [_row(r=0.1), _row(r=0.5), _row(r=0.9)]
    assert abs(naive_logged_value(rows) - 0.5) < 1e-9


def test_doubly_robust_reduces_to_direct_method_when_reward_model_is_perfect():
    """If r_hat always equals the realized reward exactly, every matched
    row's correction term (reward_logged - reward_hat_logged) is exactly
    0 -- so DR should collapse to the plain direct-method average of
    reward_hat_topk_mean, with *zero* contribution from the (otherwise
    high-variance) IPS correction term."""
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(50):
        r = float(rng.random())
        matched = bool(rng.random() < 0.3)
        rows.append(_row(matched=matched, r=r, r_hat_logged=r, r_hat_topk=0.5))
    dr = doubly_robust_value(rows, catalog_n=100, k=10)
    assert abs(dr - 0.5) < 1e-9


def test_doubly_robust_has_lower_variance_than_plain_ips_with_good_reward_model():
    """The textbook reason to prefer DR over plain IPS: when the reward
    model is even roughly calibrated, DR's bootstrap CI should be
    substantially tighter than IPS's, because IPS throws away all
    information from non-matched rows while DR's direct-method term uses
    every row."""
    rng = np.random.default_rng(1)
    rows_by_user: dict[int, list[OffPolicyRow]] = {}
    for uid in range(40):
        rows = []
        for _ in range(8):
            true_r = float(np.clip(rng.normal(0.5, 0.15), 0, 1))
            r_hat = float(np.clip(true_r + rng.normal(0, 0.03), 0, 1))  # good, slightly noisy reward model
            matched = bool(rng.random() < 0.05)  # k/N-like small match rate
            rows.append(_row(matched=matched, r=true_r, r_hat_logged=r_hat, r_hat_topk=r_hat))
        rows_by_user[uid] = rows

    _, ips_lo, ips_hi = bootstrap_ci_by_user(rows_by_user, ips_value, catalog_n=200, k=10, n_boot=300, seed=0)
    _, dr_lo, dr_hi = bootstrap_ci_by_user(rows_by_user, doubly_robust_value, catalog_n=200, k=10, n_boot=300, seed=0)

    assert (dr_hi - dr_lo) < (ips_hi - ips_lo)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    rows_by_user = {
        uid: [_row(matched=bool(rng.random() < 0.2), r=float(rng.random()), r_hat_logged=0.4, r_hat_topk=0.4) for _ in range(6)]
        for uid in range(25)
    }
    point, lo, hi = bootstrap_ci_by_user(rows_by_user, ips_value, catalog_n=50, k=10, n_boot=300, seed=0)
    assert lo <= point <= hi
    assert hi > lo  # non-degenerate interval


def test_popularity_ips_uses_matched_popularity_flag_not_matched():
    rows = [_row(matched=True, matched_pop=False, r=1.0), _row(matched=False, matched_pop=True, r=0.4)]
    # ips_value only "sees" row 0 (matched=True); popularity_ips_value only "sees" row 1 (matched_pop=True).
    # Both are means over all rows (len=2), with the matching row reweighted by 1/propensity=10.
    assert abs(ips_value(rows, catalog_n=10, k=1) - (1.0 * 10) / 2) < 1e-9
    assert abs(popularity_ips_value(rows, catalog_n=10, k=1) - (0.4 * 10) / 2) < 1e-9


def test_off_policy_comparison_runs_end_to_end_on_a_small_slice(trained_funnel):
    """Integration smoke test, deliberately kept tiny (few users, few
    swipes, few bootstrap resamples) since this exercises the full
    recommend() -> score -> rerank path per swipe, which is the same
    (already expensive) machinery `offline_eval.py` uses once per user —
    here it runs once per *swipe*, so scope is kept small on purpose."""
    world, funnel, _, _, eval_users = trained_funnel
    small_eval_slice = eval_users[:3]

    rows_by_user = simulate_offpolicy_logs(world, funnel, small_eval_slice, k=10, swipes_per_session=4, seed=5)
    assert set(rows_by_user.keys()) == {u.user_id for u in small_eval_slice}
    assert all(len(rows) == 4 for rows in rows_by_user.values())

    result = run_off_policy_comparison(world, funnel, small_eval_slice, k=10, swipes_per_session=4, n_boot=50, seed=5)
    assert result["n_swipes"] == 12
    for key in ("orbit_ips", "orbit_doubly_robust", "popularity_ips"):
        r = result[key]
        assert np.isfinite(r.point) and np.isfinite(r.ci_low) and np.isfinite(r.ci_high)
        assert r.n_swipes == 12
