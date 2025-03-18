import math
import numpy as np
from scipy import optimize, stats as scipy_stats

from specverify.oracle import (
    PURPOSE_ACCEPT_UNIFORM,
    PURPOSE_RESAMPLE_UNIFORM,
    closed_form_acceptance_rates,
    exact_joint_distribution,
    inverse_cdf_sample,
    philox_uniform24,
    softmax_lse
)

PLANTED_BUG_IDS = (
    "bug1_resample_from_p",
    "bug2_unclamped_residual",
    "bug3_reused_uniform",
    "bug4_off_by_one_cdf",
    "bug5_inverted_ratio",
    "bug6_wrong_temp_one_model",
    "bug7_noncontiguous_accept"
)


def build_bins_from_target(exp_probs, n_trials, min_expected_count=5.0):
    p = np.asarray(exp_probs, dtype=np.float64)
    p = p / np.sum(p)
    min_prob = float(min_expected_count) / float(max(1, n_trials))
    keep = p >= min_prob
    m = len(p)
    bin_map = np.empty(m, dtype=np.int64)

    if np.all(keep):
        bin_map[:] = np.arange(m, dtype=np.int64)
        return bin_map, p.copy()

    kept_idx = np.where(keep)[0]
    tail_idx = np.where(~keep)[0]
    tail_mass = float(np.sum(p[tail_idx]))

    if len(kept_idx) > 0:
        if tail_mass >= min_prob:
            n_bins = len(kept_idx) + 1
            bin_probs = np.empty(n_bins, dtype=np.float64)
            for bi, orig in enumerate(kept_idx):
                bin_map[orig] = bi
                bin_probs[bi] = p[orig]
            bin_map[tail_idx] = len(kept_idx)
            bin_probs[len(kept_idx)] = tail_mass
            return bin_map, bin_probs
        smallest_kept = int(np.argmin(p[kept_idx]))
        n_bins = len(kept_idx)
        bin_probs = np.empty(n_bins, dtype=np.float64)
        for bi, orig in enumerate(kept_idx):
            bin_map[orig] = bi
            bin_probs[bi] = p[orig]
        bin_map[tail_idx] = smallest_kept
        bin_probs[smallest_kept] += tail_mass
        return bin_map, bin_probs

    order = np.argsort(p)
    bins = []
    cur_idx = []
    cur_mass = 0.0
    for idx in order:
        cur_idx.append(int(idx))
        cur_mass += float(p[idx])
        if cur_mass >= min_prob:
            bins.append((cur_idx, cur_mass))
            cur_idx = []
            cur_mass = 0.0
    if cur_idx:
        if bins:
            prev_idx, prev_mass = bins[-1]
            bins[-1] = (prev_idx + cur_idx, prev_mass + cur_mass)
        else:
            bins.append((cur_idx, cur_mass))

    bin_probs = np.empty(len(bins), dtype=np.float64)
    for bi, (idxs, mass) in enumerate(bins):
        for orig in idxs:
            bin_map[orig] = bi
        bin_probs[bi] = mass
    return bin_map, bin_probs


def _aggregate_counts(obs_counts, bin_map, n_bins):
    obs = np.asarray(obs_counts, dtype=np.float64)
    return np.bincount(bin_map, weights=obs, minlength=n_bins).astype(np.float64)


def chi_square_test(obs_counts, exp_probs, min_expected_count=5.0):
    obs = np.asarray(obs_counts, dtype=np.float64)
    n_trials = int(np.sum(obs))
    bin_map, bin_probs = build_bins_from_target(exp_probs, n_trials, min_expected_count)
    b_obs = _aggregate_counts(obs, bin_map, len(bin_probs))
    b_exp = n_trials * bin_probs
    stat = float(np.sum(((b_obs - b_exp) ** 2) / b_exp))
    dof = max(0, len(bin_probs) - 1)
    p_val = float(scipy_stats.chi2.sf(stat, dof)) if dof >= 1 else 1.0
    return {"stat": stat, "dof": dof, "p_value": p_val, "n_bins": len(bin_probs)}


def g_test(obs_counts, exp_probs, min_expected_count=5.0):
    obs = np.asarray(obs_counts, dtype=np.float64)
    n_trials = int(np.sum(obs))
    bin_map, bin_probs = build_bins_from_target(exp_probs, n_trials, min_expected_count)
    b_obs = _aggregate_counts(obs, bin_map, len(bin_probs))
    b_exp = n_trials * bin_probs
    nz = b_obs > 0.0
    stat = float(2.0 * np.sum(b_obs[nz] * np.log(b_obs[nz] / b_exp[nz])))
    dof = max(0, len(bin_probs) - 1)
    p_val = float(scipy_stats.chi2.sf(stat, dof)) if dof >= 1 else 1.0
    return {"stat": stat, "dof": dof, "p_value": p_val, "n_bins": len(bin_probs)}


def holm_bonferroni(p_values, alpha=0.01):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=bool)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj, adj < float(alpha)


def noncentrality_for_power(dof, alpha=0.01, power=0.99):
    if dof < 1:
        return 0.0
    crit = float(scipy_stats.chi2.isf(alpha, dof))

    def obj(nc):
        return float(scipy_stats.ncx2.sf(crit, dof, nc)) - float(power)

    hi = max(10.0, float(dof) * 4.0)
    while obj(hi) < 0.0:
        hi *= 2.0
    return float(optimize.brentq(obj, 1e-9, hi))


def detectable_tvd(dof, n_trials, alpha=0.01, power=0.99):
    if dof < 1 or n_trials < 1:
        return 1.0
    nc = noncentrality_for_power(dof, alpha=alpha, power=power)
    return 0.5 * math.sqrt(nc / float(n_trials))


def required_trials_for_tvd(dof, tvd, alpha=0.01, power=0.99):
    nc = noncentrality_for_power(dof, alpha=alpha, power=power)
    return int(math.ceil(nc / (4.0 * float(tvd) * float(tvd))))


def tvd_with_ci(obs_counts, exp_probs, min_expected_count=5.0, n_boot=500, ci_level=0.99, seed=0):
    obs = np.asarray(obs_counts, dtype=np.int64)
    n_trials = int(np.sum(obs))
    bin_map, bin_probs = build_bins_from_target(exp_probs, n_trials, min_expected_count)
    b_obs = _aggregate_counts(obs, bin_map, len(bin_probs))
    p_hat = b_obs / float(n_trials)
    tvd_est = 0.5 * float(np.sum(np.abs(p_hat - bin_probs)))

    # expected L1 noise under null multinomial via normal approximation
    noise_baseline = 0.5 * float(np.sum(np.sqrt(2.0 * bin_probs * (1.0 - bin_probs) / (math.pi * float(n_trials)))))

    rng = np.random.default_rng(seed)
    boot_counts = rng.multinomial(n_trials, p_hat, size=n_boot)
    boot_probs = boot_counts.astype(np.float64) / float(n_trials)
    boot_tvds = 0.5 * np.sum(np.abs(boot_probs - bin_probs[None, :]), axis=-1)
    tail = 0.5 * (1.0 - float(ci_level))
    ci_low = float(np.quantile(boot_tvds, tail))
    ci_high = float(np.quantile(boot_tvds, 1.0 - tail))
    return {
        "tvd_est": tvd_est,
        "tvd_ci_low": ci_low,
        "tvd_ci_high": ci_high,
        "tvd_noise_baseline": noise_baseline
    }


def acceptance_ci_check(accepted_counts, draft_len, expected_accepted, n_probs=None, z=2.5758293035489004):
    arr = np.asarray(accepted_counts, dtype=np.float64)
    n = len(arr)
    mean_acc = float(np.mean(arr))
    if n_probs is not None:
        ks = np.arange(len(n_probs), dtype=np.float64)
        mu = float(np.sum(ks * n_probs))
        var = float(np.sum(((ks - mu) ** 2) * n_probs))
    else:
        mu = float(expected_accepted)
        var = float(np.var(arr, ddof=1)) if n > 1 else float(draft_len) ** 2 * 0.25
    se = math.sqrt(max(0.0, var) / float(max(1, n)))
    ci_low = mu - z * se
    ci_high = mu + z * se
    return {
        "accept_rate_measured": mean_acc / float(draft_len),
        "accept_rate_closed_form": float(expected_accepted) / float(draft_len),
        "accept_ci_low": ci_low / float(draft_len),
        "accept_ci_high": ci_high / float(draft_len),
        "in_ci": ci_low <= mean_acc <= ci_high
    }


def verify_planted_bug(target_logits, draft_logits, draft_tokens, bug_id, temperature=1.0, seed=0, step=0, row_offset=0):
    if bug_id not in PLANTED_BUG_IDS:
        raise ValueError(f"unknown bug_id: {bug_id}")

    t_batch = np.asarray(target_logits, dtype=np.float64)
    d_batch = np.asarray(draft_logits, dtype=np.float64)
    tok = np.asarray(draft_tokens, dtype=np.int32)
    b, k, v = d_batch.shape
    global_rows = np.arange(b, dtype=np.int64) + int(row_offset)

    t_temp = float(temperature)
    d_temp = 1.0 if bug_id == "bug6_wrong_temp_one_model" else float(temperature)

    p_probs, p_lse = softmax_lse(t_batch, t_temp)
    q_probs, q_lse = softmax_lse(d_batch, d_temp)

    u_acc_all = np.stack([philox_uniform24(seed, global_rows, pos, step, PURPOSE_ACCEPT_UNIFORM) for pos in range(k)], axis=-1)
    rows_idx = np.arange(b)
    accept_mat = np.empty((b, k), dtype=bool)

    for pos in range(k):
        x = tok[:, pos]
        t_x = t_batch[rows_idx, pos, x]
        d_x = d_batch[rows_idx, pos, x]
        t_neg_inf = (~np.isfinite(t_x)) & (t_x < 0.0)
        d_neg_inf = (~np.isfinite(d_x)) & (d_x < 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = (t_x / t_temp - p_lse[:, pos]) - (d_x / d_temp - q_lse[:, pos])
            if bug_id == "bug5_inverted_ratio":
                log_ratio = -log_ratio
            log_u = np.log(u_acc_all[:, pos])
        u = u_acc_all[:, pos]
        accept_mat[:, pos] = (~t_neg_inf) & (d_neg_inf | (log_ratio >= 0.0) | (u == 0.0) | (log_u < log_ratio))

    first_rej = np.cumprod(accept_mat.astype(np.int32), axis=-1).sum(axis=-1).astype(np.int32)
    if bug_id == "bug7_noncontiguous_accept":
        accepted_counts = accept_mat.sum(axis=-1).astype(np.int32)
    else:
        accepted_counts = first_rej

    if bug_id == "bug3_reused_uniform":
        u_res = u_acc_all[rows_idx, np.minimum(first_rej, k - 1)]
    else:
        u_res = philox_uniform24(seed, global_rows, first_rej, step, PURPOSE_RESAMPLE_UNIFORM)

    p_n = p_probs[rows_idx, first_rej]
    q_n = q_probs[rows_idx, np.minimum(first_rej, k - 1)]

    if bug_id == "bug2_unclamped_residual":
        diff = p_n - q_n
        cdf = np.cumsum(diff, axis=-1)
        thresh = u_res[:, None] * cdf[:, -1:]
        hits = cdf > thresh
        any_hit = np.any(hits, axis=-1)
        res_tok = np.where(any_hit, np.argmax(hits, axis=-1), v - 1).astype(np.int32)
        bonus_tok = inverse_cdf_sample(p_n, u_res)
        next_tokens = np.where(first_rej < k, res_tok, bonus_tok).astype(np.int32)
        return accepted_counts, next_tokens

    if bug_id == "bug1_resample_from_p":
        w = p_n
    else:
        w_res = np.maximum(0.0, p_n - q_n)
        z_res = np.sum(w_res, axis=-1, keepdims=True)
        w = np.where((first_rej[:, None] < k) & (z_res > 0.0), w_res, p_n)

    next_tokens = inverse_cdf_sample(w, u_res)
    if bug_id == "bug4_off_by_one_cdf":
        next_tokens = np.minimum(v - 1, next_tokens + 1).astype(np.int32)
    return accepted_counts, next_tokens


def evaluate_ta_joint(accepted_counts, next_tokens, target_logits, draft_logits, temperature=1.0, alpha=0.01, seed=0):
    acc = np.asarray(accepted_counts, dtype=np.int64)
    nxt = np.asarray(next_tokens, dtype=np.int64)
    k, v = draft_logits.shape
    n_trials = len(acc)

    joint_exp = exact_joint_distribution(target_logits, draft_logits, temperature=temperature)
    flat_idx = acc * v + nxt
    obs_counts = np.bincount(flat_idx, minlength=(k + 1) * v)
    exp_probs = joint_exp.reshape(-1)

    chi2 = chi_square_test(obs_counts, exp_probs)
    gtest = g_test(obs_counts, exp_probs)
    tvd = tvd_with_ci(obs_counts, exp_probs, ci_level=1.0 - alpha, seed=seed)
    det_tvd = detectable_tvd(chi2["dof"], n_trials, alpha=alpha, power=0.99)

    _, exp_acc = closed_form_acceptance_rates(target_logits[None, ...], draft_logits[None, ...], temperature=temperature)
    n_probs = np.sum(joint_exp, axis=-1)
    acc_ci = acceptance_ci_check(acc, k, float(exp_acc[0]), n_probs=n_probs)

    return {
        "n_trials": n_trials,
        "chi2": chi2,
        "g_test": gtest,
        "tvd": tvd,
        "detectable_tvd": det_tvd,
        "acceptance": acc_ci
    }

