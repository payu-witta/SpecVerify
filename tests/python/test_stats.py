import numpy as np
import pytest

from specverify.oracle import PURPOSE_DRAFT_SAMPLE, sample_categorical_oracle, verify_oracle
from specverify.stats import (
    PLANTED_BUG_IDS,
    build_bins_from_target,
    detectable_tvd,
    evaluate_ta_joint,
    holm_bonferroni,
    required_trials_for_tvd,
    verify_planted_bug
)


def _make_dev_ta_logits(seed=101, k=3, v=8):
    rng = np.random.default_rng(seed)
    t = rng.normal(loc=0.0, scale=1.5, size=(k + 1, v))
    d = t[:k] + rng.normal(loc=0.0, scale=0.8, size=(k, v))
    return t, d


def test_binning_and_power_helpers():
    exp_probs = np.array([0.4, 0.3, 0.2, 0.09, 0.005, 0.003, 0.002])
    bin_map, bin_probs = build_bins_from_target(exp_probs, n_trials=1000, min_expected_count=5.0)
    assert np.all(bin_probs * 1000 >= 5.0)
    assert np.isclose(np.sum(bin_probs), 1.0)
    assert len(bin_map) == len(exp_probs)

    adj, rej = holm_bonferroni([0.001, 0.004, 0.02, 0.5], alpha=0.01)
    assert np.allclose(adj, [0.004, 0.012, 0.04, 0.5])
    assert list(rej) == [True, False, False, False]

    n_req = required_trials_for_tvd(dof=15, tvd=0.01, alpha=0.01, power=0.99)
    det = detectable_tvd(dof=15, n_trials=n_req, alpha=0.01, power=0.99)
    assert det <= 0.01 + 1e-6


def test_oracle_passes_and_all_7_planted_bugs_rejected():
    n_trials = 100000
    k, v = 3, 8
    temp = 0.7
    t_1d, d_1d = _make_dev_ta_logits(seed=101, k=k, v=v)

    t_batch = np.broadcast_to(t_1d[None, :, :], (n_trials, k + 1, v))
    d_batch = np.broadcast_to(d_1d[None, :, :], (n_trials, k, v))
    draft_tokens = sample_categorical_oracle(d_batch, temperature=temp, seed=2025, step=0, purpose=PURPOSE_DRAFT_SAMPLE)

    acc_o, nxt_o = verify_oracle(t_batch, d_batch, draft_tokens, temperature=temp, seed=2025, step=0)
    res_o = evaluate_ta_joint(acc_o, nxt_o, t_1d, d_1d, temperature=temp, alpha=0.01, seed=1)
    assert res_o["chi2"]["p_value"] > 0.01
    assert res_o["g_test"]["p_value"] > 0.01
    assert res_o["acceptance"]["in_ci"]

    bug_pvals = []
    for bug_id in PLANTED_BUG_IDS:
        acc_b, nxt_b = verify_planted_bug(t_batch, d_batch, draft_tokens, bug_id=bug_id, temperature=temp, seed=2025, step=0)
        res_b = evaluate_ta_joint(acc_b, nxt_b, t_1d, d_1d, temperature=temp, alpha=0.01, seed=1)
        bug_pvals.append(res_b["chi2"]["p_value"])

    _, rejected = holm_bonferroni(bug_pvals, alpha=0.01)
    assert np.all(rejected), f"surviving bugs: {[b for b, r in zip(PLANTED_BUG_IDS, rejected) if not r]}"
