import numpy as np

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10

UNIFORM_SCALE_24 = 5.9604644775390625e-8
UNIFORM_SCALE_23 = 1.1920928955078125e-7

PURPOSE_DRAFT_SAMPLE = 0
PURPOSE_ACCEPT_UNIFORM = 1
PURPOSE_RESAMPLE_UNIFORM = 2
PURPOSE_GUMBEL_NOISE = 3


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    x0 = np.asarray(c0, dtype=np.uint32).copy()
    x1 = np.asarray(c1, dtype=np.uint32).copy()
    x2 = np.asarray(c2, dtype=np.uint32).copy()
    x3 = np.asarray(c3, dtype=np.uint32).copy()
    key0 = np.asarray(k0, dtype=np.uint32).copy()
    key1 = np.asarray(k1, dtype=np.uint32).copy()

    m0 = np.uint64(PHILOX_M0)
    m1 = np.uint64(PHILOX_M1)
    w0 = np.uint32(PHILOX_W0)
    w1 = np.uint32(PHILOX_W1)
    mask = np.uint64(0xFFFFFFFF)

    for r in range(PHILOX_ROUNDS):
        p0 = m0 * x0.astype(np.uint64)
        p1 = m1 * x2.astype(np.uint64)
        hi0 = (p0 >> np.uint64(32)).astype(np.uint32)
        lo0 = (p0 & mask).astype(np.uint32)
        hi1 = (p1 >> np.uint64(32)).astype(np.uint32)
        lo1 = (p1 & mask).astype(np.uint32)
        x0 = hi1 ^ x1 ^ key0
        x1 = lo1
        x2 = hi0 ^ x3 ^ key1
        x3 = lo0
        if r < PHILOX_ROUNDS - 1:
            key0 = ((key0.astype(np.uint64) + np.uint64(w0)) & mask).astype(np.uint32)
            key1 = ((key1.astype(np.uint64) + np.uint64(w1)) & mask).astype(np.uint32)

    return x0, x1, x2, x3


def philox_uniform24(seed, global_row, pos, step, purpose):
    k0 = np.uint32(int(seed) & 0xFFFFFFFF)
    k1 = np.uint32((int(seed) >> 32) & 0xFFFFFFFF)
    gr = np.asarray(global_row, dtype=np.uint64)
    c0 = (gr & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c1 = np.asarray(pos, dtype=np.uint32)
    c2 = np.uint32(int(step) & 0xFFFFFFFF)
    c3_val = (int(purpose) & 0xFF) | (((int(step) >> 32) & 0xFFFF) << 8)
    c3 = (np.uint32(c3_val) | (((gr >> np.uint64(32)) & np.uint64(0xFF)) << np.uint64(24))).astype(np.uint32)
    o0, _, _, _ = philox4x32_10(c0, c1, c2, c3, k0, k1)
    return (o0 >> np.uint32(8)).astype(np.float64) * UNIFORM_SCALE_24


def philox_gumbel_u23(seed, global_row, pos, step, vocab_size):
    k0 = np.uint32(int(seed) & 0xFFFFFFFF)
    k1 = np.uint32((int(seed) >> 32) & 0xFFFFFFFF)
    n_quads = (vocab_size + 3) // 4
    gr = np.asarray(global_row, dtype=np.uint64)[:, None]
    c0 = (gr & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c1 = np.broadcast_to(np.uint32(pos), (gr.shape[0], n_quads))
    c2 = np.broadcast_to(np.arange(n_quads, dtype=np.uint32)[None, :], (gr.shape[0], n_quads))
    c3 = np.broadcast_to(np.uint32(PURPOSE_GUMBEL_NOISE | ((int(step) & 0xFFFFFF) << 8)), (gr.shape[0], n_quads))
    o0, o1, o2, o3 = philox4x32_10(np.broadcast_to(c0, c2.shape), c1, c2, c3, k0, k1)
    words = np.stack([o0, o1, o2, o3], axis=-1).reshape(gr.shape[0], n_quads * 4)[:, :vocab_size]
    return ((words >> np.uint32(9)).astype(np.float64) + 0.5) * UNIFORM_SCALE_23


def softmax_lse(logits, temperature):
    x = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = np.max(x, axis=-1, keepdims=True)
    finite_max = np.where(np.isfinite(m), m, 0.0)
    shifted = np.where(np.isfinite(x), x - finite_max, -np.inf)
    ex = np.exp(shifted)
    s = np.sum(ex, axis=-1, keepdims=True)
    probs = np.where(s > 0.0, ex / np.where(s > 0.0, s, 1.0), 0.0)
    lse = np.where(s > 0.0, finite_max + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)
    return probs, lse[..., 0]


def inverse_cdf_sample(weights, u):
    w = np.asarray(weights, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    z = np.sum(w, axis=-1)
    cdf = np.cumsum(w, axis=-1)
    thresh = u_arr[..., None] * z[..., None]
    hits = cdf > thresh
    any_hit = np.any(hits, axis=-1)
    first_hit = np.argmax(hits, axis=-1)
    pos_mask = w > 0.0
    v = w.shape[-1]
    rev_idx = v - 1 - np.argmax(pos_mask[..., ::-1], axis=-1)
    has_pos = np.any(pos_mask, axis=-1)
    fallback = np.where(has_pos, rev_idx, 0)
    return np.where(any_hit, first_hit, fallback).astype(np.int32)


def sample_categorical_oracle(logits, temperature=1.0, seed=0, step=0, row_offset=0, row_indices=None, external_u=None, purpose=PURPOSE_DRAFT_SAMPLE, method="inverse_cdf"):
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
        squeeze_pos = True
    else:
        squeeze_pos = False

    if row_indices is not None:
        idx = np.asarray(row_indices, dtype=np.int64)
        arr = arr[idx]
        global_rows = idx + int(row_offset)
    else:
        global_rows = np.arange(arr.shape[0], dtype=np.int64) + int(row_offset)

    b, p_cnt, v = arr.shape
    if float(temperature) == 0.0:
        out = np.argmax(arr, axis=-1).astype(np.int32)
        return out[:, 0] if squeeze_pos else out

    out = np.empty((b, p_cnt), dtype=np.int32)
    if method == "inverse_cdf":
        probs, _ = softmax_lse(arr, temperature)
        for pos in range(p_cnt):
            if external_u is not None:
                u_pos = np.asarray(external_u, dtype=np.float64)
                u = u_pos if u_pos.ndim == 1 else u_pos[:, pos]
            else:
                u = philox_uniform24(seed, global_rows, pos, step, purpose)
            out[:, pos] = inverse_cdf_sample(probs[:, pos, :], u)
    elif method == "gumbel_max":
        scaled = arr / float(temperature)
        for pos in range(p_cnt):
            u_open = philox_gumbel_u23(seed, global_rows, pos, step, v)
            g = -np.log(-np.log(u_open))
            noisy = np.where(np.isfinite(scaled[:, pos, :]), scaled[:, pos, :] + g, -np.inf)
            out[:, pos] = np.argmax(noisy, axis=-1).astype(np.int32)
    else:
        raise ValueError(f"unknown sample method: {method}")

    return out[:, 0] if squeeze_pos else out


def verify_oracle(target_logits, draft_logits, draft_tokens, temperature=1.0, seed=0, step=0, row_offset=0, row_indices=None, external_accept_u=None, external_resample_u=None):
    t_all = np.asarray(target_logits, dtype=np.float64)
    d_all = np.asarray(draft_logits, dtype=np.float64)
    tok = np.asarray(draft_tokens, dtype=np.int32)

    if row_indices is not None:
        idx = np.asarray(row_indices, dtype=np.int64)
        t_batch = t_all[idx]
        d_batch = d_all[idx]
        global_rows = idx + int(row_offset)
    else:
        t_batch = t_all
        d_batch = d_all
        global_rows = np.arange(t_batch.shape[0], dtype=np.int64) + int(row_offset)

    b, k, _ = d_batch.shape
    rows_idx = np.arange(b)

    if float(temperature) == 0.0:
        t_argmax = np.argmax(t_batch, axis=-1).astype(np.int32)
        matches = tok == t_argmax[:, :-1]
        accepted_counts = np.cumprod(matches.astype(np.int32), axis=-1).sum(axis=-1).astype(np.int32)
        next_tokens = t_argmax[rows_idx, accepted_counts].astype(np.int32)
        return accepted_counts, next_tokens

    p_probs, p_lse = softmax_lse(t_batch, temperature)
    q_probs, q_lse = softmax_lse(d_batch, temperature)

    if external_accept_u is not None:
        u_acc_all = np.asarray(external_accept_u, dtype=np.float64)
    else:
        u_acc_all = np.stack([philox_uniform24(seed, global_rows, pos, step, PURPOSE_ACCEPT_UNIFORM) for pos in range(k)], axis=-1)

    accept_mat = np.empty((b, k), dtype=bool)
    inv_t = 1.0 / float(temperature)
    for pos in range(k):
        x = tok[:, pos]
        t_x = t_batch[rows_idx, pos, x]
        d_x = d_batch[rows_idx, pos, x]
        t_neg_inf = (~np.isfinite(t_x)) & (t_x < 0.0)
        d_neg_inf = (~np.isfinite(d_x)) & (d_x < 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = (t_x * inv_t - p_lse[:, pos]) - (d_x * inv_t - q_lse[:, pos])
            log_u = np.log(u_acc_all[:, pos])
        u = u_acc_all[:, pos]
        accept_mat[:, pos] = (~t_neg_inf) & (d_neg_inf | (log_ratio >= 0.0) | (u == 0.0) | (log_u < log_ratio))

    accepted_counts = np.cumprod(accept_mat.astype(np.int32), axis=-1).sum(axis=-1).astype(np.int32)
    if external_resample_u is not None:
        u_res = np.asarray(external_resample_u, dtype=np.float64)
    else:
        u_res = philox_uniform24(seed, global_rows, accepted_counts, step, PURPOSE_RESAMPLE_UNIFORM)

    p_n = p_probs[rows_idx, accepted_counts]
    q_n = q_probs[rows_idx, np.minimum(accepted_counts, k - 1)]
    w_res = np.maximum(0.0, p_n - q_n)
    z_res = np.sum(w_res, axis=-1, keepdims=True)
    w = np.where((accepted_counts[:, None] < k) & (z_res > 0.0), w_res, p_n)
    next_tokens = inverse_cdf_sample(w, u_res)
    return accepted_counts, next_tokens


def closed_form_acceptance_rates(target_logits, draft_logits, temperature=1.0):
    t = np.asarray(target_logits, dtype=np.float64)
    d = np.asarray(draft_logits, dtype=np.float64)
    if float(temperature) == 0.0:
        t_arg = np.argmax(t[:, :-1, :], axis=-1)
        d_arg = np.argmax(d, axis=-1)
        alpha = (t_arg == d_arg).astype(np.float64)
    else:
        p, _ = softmax_lse(t[:, :-1, :], temperature)
        q, _ = softmax_lse(d, temperature)
        alpha = np.sum(np.minimum(p, q), axis=-1)

    surv = np.cumprod(alpha, axis=-1)
    expected_accepted = np.sum(surv, axis=-1)
    return alpha, expected_accepted


def exact_joint_distribution(target_logits, draft_logits, temperature=1.0):
    t = np.asarray(target_logits, dtype=np.float64)
    d = np.asarray(draft_logits, dtype=np.float64)
    k, v = d.shape
    joint = np.zeros((k + 1, v), dtype=np.float64)

    if float(temperature) == 0.0:
        t_arg = np.argmax(t, axis=-1)
        d_arg = np.argmax(d, axis=-1)
        n = k
        for pos in range(k):
            if d_arg[pos] != t_arg[pos]:
                n = pos
                break
        joint[n, t_arg[n]] = 1.0
        return joint

    p, _ = softmax_lse(t, temperature)
    q, _ = softmax_lse(d, temperature)
    surv = 1.0
    for pos in range(k):
        alpha_i = float(np.sum(np.minimum(p[pos], q[pos])))
        res = np.maximum(0.0, p[pos] - q[pos])
        res_sum = float(np.sum(res))
        if res_sum > 0.0:
            joint[pos] = surv * (1.0 - alpha_i) * (res / res_sum)
        surv *= alpha_i
    joint[k] = surv * p[k]
    return joint
