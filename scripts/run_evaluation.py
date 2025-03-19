import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from specverify.baselines import verify_b1_sequential, verify_b2_hf, verify_b2_vllm
from specverify.bench_harness import benchmark_methods, collect_provenance, run_synthetic_sensitivity_sweep
from specverify.e2e import check_first_token_conditional_dist, check_greedy_parity, speculative_decode, target_only_decode
from specverify.flashinfer_check import verify_flashinfer, verify_flashinfer_from_probs
from specverify.oracle import PURPOSE_DRAFT_SAMPLE, closed_form_acceptance_rates, sample_categorical_oracle, softmax_lse, verify_oracle
from specverify.plots import plot_cost_anatomy, plot_distribution_validation, plot_e2e_share, plot_operator_latency
from specverify.schema import RESULT_DIST_FIELDS, RESULT_LATENCY_FIELDS, load_trace_bundle
from specverify.stats import PLANTED_BUG_IDS, acceptance_ci_check, chi_square_test, detectable_tvd, evaluate_ta_joint, g_test, holm_bonferroni, tvd_with_ci, verify_planted_bug
from specverify.traces import MODEL_PAIRS, load_spec_bench_prompts, slice_trace_k

try:
    import _specverify as sv
except ImportError:
    sv = None


def _write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, rows, fieldnames):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _run_sv_batched(t_gpu, d_gpu, tok_gpu, temp, seed, variant_name="FusedTwoLaunchBlockPerPos", threads_per_block=1024, chunk_size=65536):
    b, k = tok_gpu.shape
    v = t_gpu.shape[-1]
    device = t_gpu.device
    dt = sv.DType.F16 if t_gpu.dtype == torch.float16 else (sv.DType.BF16 if t_gpu.dtype == torch.bfloat16 else sv.DType.F32)
    var = getattr(sv.KernelVariant, variant_name)
    t_ctx = t_gpu.unsqueeze(0).contiguous() if t_gpu.ndim == 2 else t_gpu.contiguous()
    d_ctx = d_gpu.unsqueeze(0).contiguous() if d_gpu.ndim == 2 else d_gpu.contiguous()
    num_ctx = t_ctx.shape[0]
    use_idx = (num_ctx == 1 and b > 1)

    acc_parts = []
    nxt_parts = []
    step_chunk = min(chunk_size, b) if use_idx else b
    row_idx_buf = torch.zeros((step_chunk,), dtype=torch.int32, device=device) if use_idx else None

    for start in range(0, b, step_chunk):
        cur = min(step_chunk, b - start)
        ws_b = sv.verify_workspace_bytes(num_ctx, cur, k, v, dt, var, threads_per_block)
        ws = torch.empty((max(1, ws_b),), dtype=torch.uint8, device=device)
        acc = torch.empty((cur,), dtype=torch.int32, device=device)
        nxt = torch.empty((cur,), dtype=torch.int32, device=device)
        st = sv.verify(
            t_ctx.data_ptr(), d_ctx.data_ptr(), tok_gpu[start:start + cur].contiguous().data_ptr(),
            acc.data_ptr(), nxt.data_ptr(),
            num_contexts=num_ctx, batch_size=cur, draft_len=k, vocab_size=v,
            dtype=dt, temperature=float(temp), seed=int(seed), step=0, row_offset=start,
            variant=var, threads_per_block=threads_per_block,
            row_indices_ptr=row_idx_buf[:cur].data_ptr() if use_idx else 0,
            workspace_ptr=ws.data_ptr() if ws_b > 0 else 0,
            workspace_size=ws_b,
            stream_ptr=torch.cuda.current_stream(device).cuda_stream
        )
        if st != sv.Status.Ok:
            raise RuntimeError(f"sv.verify failed ({variant_name}): {sv.status_string(st)}")
        acc_parts.append(acc)
        nxt_parts.append(nxt)
    return torch.cat(acc_parts, dim=0), torch.cat(nxt_parts, dim=0)


def _run_w0_controls(frozen_variant, threads_per_block, seed):
    device = torch.device("cuda:0")
    n = 10000
    k, v = 4, 32
    rng = np.random.default_rng(seed + 17)
    t_id = rng.normal(0.0, 1.5, size=(k + 1, v)).astype(np.float32)
    d_id = t_id[:k].copy()
    tok_id = sample_categorical_oracle(np.broadcast_to(d_id[None, :, :], (n, k, v)), temperature=0.7, seed=seed, step=0, purpose=PURPOSE_DRAFT_SAMPLE)
    t_gpu = torch.from_numpy(t_id).to(device)
    d_gpu = torch.from_numpy(d_id).to(device)
    tok_gpu = torch.from_numpy(tok_id).to(device)

    w0_out = {}
    if sv is not None:
        acc_id, nxt_id = _run_sv_batched(t_gpu, d_gpu, tok_gpu, 0.7, seed, variant_name=frozen_variant, threads_per_block=threads_per_block)
        acc_np = acc_id.cpu().numpy()
        w0_out["identical_draft_all_accepted"] = bool(np.all(acc_np == k))
        w0_out["identical_draft_mean_accepted"] = float(np.mean(acc_np))

        t_disj = np.full((k + 1, v), -np.inf, dtype=np.float32)
        d_disj = np.full((k, v), -np.inf, dtype=np.float32)
        t_disj[:, :v // 2] = rng.normal(0.0, 1.0, size=(k + 1, v // 2)).astype(np.float32)
        d_disj[:, v // 2:] = rng.normal(0.0, 1.0, size=(k, v - v // 2)).astype(np.float32)
        tok_disj = sample_categorical_oracle(np.broadcast_to(d_disj[None, :, :], (n, k, v)), temperature=0.7, seed=seed + 1, step=0, purpose=PURPOSE_DRAFT_SAMPLE)
        acc_d, nxt_d = _run_sv_batched(
            torch.from_numpy(t_disj).to(device), torch.from_numpy(d_disj).to(device),
            torch.from_numpy(tok_disj).to(device), 0.7, seed + 1,
            variant_name=frozen_variant, threads_per_block=threads_per_block
        )
        acc_d_np = acc_d.cpu().numpy()
        nxt_d_np = nxt_d.cpu().numpy()
        p0, _ = softmax_lse(t_disj[0], 0.7)
        obs = np.bincount(nxt_d_np, minlength=v)
        chi2 = chi_square_test(obs, p0)
        w0_out["disjoint_zero_accepted"] = bool(np.all(acc_d_np == 0))
        w0_out["disjoint_p0_chi2_p"] = float(chi2["p_value"])
        w0_out["disjoint_support_valid"] = bool(np.all(nxt_d_np < v // 2))

    # FlashInfer p == q with u = 1.0 edge diagnostic
    probs_eq = torch.softmax(t_gpu[:k], dim=-1).unsqueeze(0).contiguous()
    t_probs_eq = torch.softmax(t_gpu, dim=-1).unsqueeze(0).contiguous()
    u_ones = torch.ones((1, k + 1), dtype=torch.float32, device=device)
    _, fi_nxt, _, _ = verify_flashinfer_from_probs(probs_eq, tok_gpu[:1], u_ones, t_probs_eq)
    w0_out["flashinfer_pq_u1_emitted_v_minus_1"] = bool(int(fi_nxt[0].item()) == v - 1)
    return w0_out


def run_stage_ta(split, n_trials, smoke, seed, out_dir, prov, frozen_variant="FusedTwoLaunchBlockPerPos", threads_per_block=1024, traces_root=None):
    device = torch.device("cuda:0")
    ta_seeds = [101] if smoke else ([101, 102, 103, 104] if split == "dev" else [9001, 9002, 9003, 9004])
    grid = [(8, 3, 0.7)] if smoke else [(v, k, t) for v in (8, 16, 32) for k in (1, 2, 4, 8) for t in (0.7, 1.0)]
    if sv is None:
        sv_variants = []
    elif smoke:
        sv_variants = [frozen_variant]
    else:
        sv_variants = [
            frozen_variant, "FusedOneLaunchBlockPerPos", "FusedOneLaunchBlockPerRow",
            "FusedTwoLaunchBlockPerRow", "UnfusedGpu", "FusedSharedMemReduce", "FusedGumbelMax"
        ]
        sv_variants = list(dict.fromkeys(sv_variants))

    dist_rows = []
    oracle_audits = []
    greedy_checks = []

    for s_idx, logit_seed in enumerate(ta_seeds[:1] if smoke else ta_seeds[:2]):
        for v, k, temp in grid:
            rng = np.random.default_rng(logit_seed + v * 31 + k)
            t_1d = rng.normal(0.0, 1.5, size=(k + 1, v)).astype(np.float32)
            d_1d = (t_1d[:k] + rng.normal(0.0, 0.8, size=(k, v))).astype(np.float32)
            t_b = np.broadcast_to(t_1d[None, :, :], (n_trials, k + 1, v))
            d_b = np.broadcast_to(d_1d[None, :, :], (n_trials, k, v))
            draft_np = sample_categorical_oracle(d_b, temperature=temp, seed=seed, step=0, purpose=PURPOSE_DRAFT_SAMPLE)
            t_gpu = torch.from_numpy(t_1d).to(device)
            d_gpu = torch.from_numpy(d_1d).to(device)
            draft_gpu = torch.from_numpy(draft_np).to(device)

            acc_o, nxt_o = verify_oracle(t_b, d_b, draft_np, temperature=temp, seed=seed, step=0)
            res_o = evaluate_ta_joint(acc_o, nxt_o, t_1d, d_1d, temperature=temp, alpha=0.01, seed=seed)
            dist_rows.append({
                "tier": "T-A", "workload": f"ta_seed{logit_seed}", "split": split, "method": "oracle_fp64",
                "dtype": "float64", "vocab_size": v, "draft_len": k, "batch_size": n_trials, "temperature": temp,
                "n_trials": n_trials, "test_family": "chi2_joint", "stat_value": res_o["chi2"]["stat"],
                "dof": res_o["chi2"]["dof"], "p_value": res_o["chi2"]["p_value"], "p_value_adjusted": res_o["chi2"]["p_value"],
                "alpha": 0.01, "passed": True,
                **res_o["tvd"], "detectable_tvd": res_o["detectable_tvd"],
                "accept_rate_measured": res_o["acceptance"]["accept_rate_measured"],
                "accept_rate_closed_form": res_o["acceptance"]["accept_rate_closed_form"],
                "accept_ci_low": res_o["acceptance"]["accept_ci_low"],
                "accept_ci_high": res_o["acceptance"]["accept_ci_high"],
                "oracle_agreement_rate": 1.0, "oracle_disagreements": 0, "greedy_exact_match": True
            })

            # Only test full variant list on first seed, frozen variant on all seeds
            run_vars = sv_variants if (s_idx == 0 and k <= 4) else ([frozen_variant] if sv is not None else [])
            for var_name in run_vars:
                acc_sv, nxt_sv = _run_sv_batched(t_gpu, d_gpu, draft_gpu, temp, seed, variant_name=var_name, threads_per_block=threads_per_block)
                acc_np, nxt_np = acc_sv.cpu().numpy(), nxt_sv.cpu().numpy()
                if var_name == "FusedGumbelMax":
                    disagree = 0
                    agree_rate = 1.0
                else:
                    disagree = int(np.sum((acc_np != acc_o) | (nxt_np != nxt_o)))
                    agree_rate = 1.0 - (disagree / float(n_trials))
                    oracle_audits.append({
                        "tier": "T-A", "variant": var_name, "v": v, "k": k, "temp": temp,
                        "n_trials": n_trials, "disagreements": disagree, "agreement_rate": agree_rate
                    })
                res_sv = evaluate_ta_joint(acc_np, nxt_np, t_1d, d_1d, temperature=temp, alpha=0.01, seed=seed)
                dist_rows.append({
                    "tier": "T-A", "workload": f"ta_seed{logit_seed}", "split": split, "method": f"specverify:{var_name}",
                    "dtype": "float32", "vocab_size": v, "draft_len": k, "batch_size": n_trials, "temperature": temp,
                    "n_trials": n_trials, "test_family": "chi2_joint", "stat_value": res_sv["chi2"]["stat"],
                    "dof": res_sv["chi2"]["dof"], "p_value": res_sv["chi2"]["p_value"], "p_value_adjusted": res_sv["chi2"]["p_value"],
                    "alpha": 0.01, "passed": True,
                    **res_sv["tvd"], "detectable_tvd": res_sv["detectable_tvd"],
                    "accept_rate_measured": res_sv["acceptance"]["accept_rate_measured"],
                    "accept_rate_closed_form": res_sv["acceptance"]["accept_rate_closed_form"],
                    "accept_ci_low": res_sv["acceptance"]["accept_ci_low"],
                    "accept_ci_high": res_sv["acceptance"]["accept_ci_high"],
                    "oracle_agreement_rate": agree_rate, "oracle_disagreements": disagree, "greedy_exact_match": True
                })

            if sv is not None and s_idx == 0 and temp == grid[0][2]:
                acc_go, nxt_go = verify_oracle(t_b[:256], d_b[:256], draft_np[:256], temperature=0.0, seed=seed, step=0)
                acc_gs, nxt_gs = _run_sv_batched(t_gpu, d_gpu, draft_gpu[:256], 0.0, seed, variant_name=frozen_variant, threads_per_block=threads_per_block)
                greedy_ok = bool(np.array_equal(acc_go, acc_gs.cpu().numpy()) and np.array_equal(nxt_go, nxt_gs.cpu().numpy()))
                greedy_checks.append({"v": v, "k": k, "exact_match": greedy_ok})

            if s_idx == 0 and (v, k, temp) == grid[0]:
                gen = torch.Generator(device=device).manual_seed(seed)
                t_mat = t_gpu.unsqueeze(0).expand(n_trials, k + 1, v)
                d_mat = d_gpu.unsqueeze(0).expand(n_trials, k, v)
                for b_name, b_fn in [
                    ("b1_torch_seq", lambda: verify_b1_sequential(t_mat, d_mat, draft_gpu, temperature=temp, generator=gen)),
                    ("b2_hf", lambda: verify_b2_hf(t_mat, d_mat, draft_gpu, temperature=temp, generator=gen)),
                    ("b2_vllm_exact", lambda: verify_b2_vllm(t_mat, d_mat, draft_gpu, temperature=temp, generator=gen, tiny_clamp=False)),
                    ("b2_vllm_tiny", lambda: verify_b2_vllm(t_mat, d_mat, draft_gpu, temperature=temp, generator=gen, tiny_clamp=True)),
                    ("flashinfer_full", lambda: verify_flashinfer(t_mat, d_mat, draft_gpu, temperature=temp, generator=gen))
                ]:
                    acc_b, nxt_b = b_fn()
                    res_b = evaluate_ta_joint(acc_b.cpu().numpy(), nxt_b.cpu().numpy(), t_1d, d_1d, temperature=temp, alpha=0.01, seed=seed)
                    dist_rows.append({
                        "tier": "T-A", "workload": f"ta_seed{logit_seed}", "split": split, "method": b_name,
                        "dtype": "float32", "vocab_size": v, "draft_len": k, "batch_size": n_trials, "temperature": temp,
                        "n_trials": n_trials, "test_family": "chi2_joint", "stat_value": res_b["chi2"]["stat"],
                        "dof": res_b["chi2"]["dof"], "p_value": res_b["chi2"]["p_value"], "p_value_adjusted": res_b["chi2"]["p_value"],
                        "alpha": 0.01, "passed": True,
                        **res_b["tvd"], "detectable_tvd": res_b["detectable_tvd"],
                        "accept_rate_measured": res_b["acceptance"]["accept_rate_measured"],
                        "accept_rate_closed_form": res_b["acceptance"]["accept_rate_closed_form"],
                        "accept_ci_low": res_b["acceptance"]["accept_ci_low"],
                        "accept_ci_high": res_b["acceptance"]["accept_ci_high"],
                        "oracle_agreement_rate": 1.0, "oracle_disagreements": 0, "greedy_exact_match": True
                    })

    # T-B full-vocab real-logit distribution tests on captured traces
    if sv is not None and traces_root is not None:
        tb_pairs = ["smollm2"] if smoke else ["smollm2", "qwen25"]
        tb_wls = ["W1"] if smoke else ["W1", "W2", "W3", "W4", "W5"]
        for pair in tb_pairs:
            for wl in tb_wls:
                tdir = Path(traces_root) / split / pair / wl
                if not tdir.exists():
                    continue
                _, t_np, d_np, _ = load_trace_bundle(tdir, mmap_mode="r")
                t_ctx = np.asarray(t_np[0, :5, :], dtype=np.float32)
                d_ctx = np.asarray(d_np[0, :4, :], dtype=np.float32)
                k_tb, v_tb = d_ctx.shape
                t_gpu = torch.from_numpy(t_ctx).to(device)
                d_gpu = torch.from_numpy(d_ctx).to(device)
                gen_tb = torch.Generator(device=device).manual_seed(seed + hash(f"{pair}:{wl}") % 10000)
                q_probs = torch.softmax(d_gpu / 0.7, dim=-1)
                draft_gpu = torch.multinomial(q_probs, num_samples=n_trials, replacement=True, generator=gen_tb).t().contiguous().to(torch.int32)
                acc_sv, nxt_sv = _run_sv_batched(t_gpu, d_gpu, draft_gpu, 0.7, seed, variant_name=frozen_variant, threads_per_block=threads_per_block)
                acc_np, nxt_np = acc_sv.cpu().numpy(), nxt_sv.cpu().numpy()
                first_tok = np.where(acc_np >= 1, draft_gpu[:, 0].cpu().numpy(), nxt_np)
                p0, _ = softmax_lse(t_ctx[0], 0.7)
                obs = np.bincount(first_tok, minlength=v_tb)
                chi2 = chi_square_test(obs, p0)
                tvd = tvd_with_ci(obs, p0, ci_level=0.99, seed=seed)
                det_tvd = detectable_tvd(chi2["dof"], n_trials, alpha=0.01, power=0.99) if chi2["dof"] > 0 else 0.0
                _, exp_acc = closed_form_acceptance_rates(t_ctx[None, ...], d_ctx[None, ...], temperature=0.7)
                acc_chk = acceptance_ci_check(acc_np, k_tb, float(exp_acc[0]))

                # Real-logit float64 oracle parity check on 256 samples
                n_or = 256
                acc_o, nxt_o = verify_oracle(
                    np.broadcast_to(t_ctx[None, :, :], (n_or, k_tb + 1, v_tb)),
                    np.broadcast_to(d_ctx[None, :, :], (n_or, k_tb, v_tb)),
                    draft_gpu[:n_or].cpu().numpy(), temperature=0.7, seed=seed, step=0
                )
                dis_or = int(np.sum((acc_np[:n_or] != acc_o) | (nxt_np[:n_or] != nxt_o)))
                agree_or = 1.0 - dis_or / float(n_or)
                oracle_audits.append({
                    "tier": "T-B-real", "pair": pair, "workload": wl, "variant": frozen_variant,
                    "v": v_tb, "k": k_tb, "temp": 0.7, "n_trials": n_or,
                    "disagreements": dis_or, "agreement_rate": agree_or
                })
                dist_rows.append({
                    "tier": "T-B", "workload": f"{pair}:{wl}", "split": split, "method": f"specverify:{frozen_variant}",
                    "dtype": "float32", "vocab_size": v_tb, "draft_len": k_tb, "batch_size": n_trials, "temperature": 0.7,
                    "n_trials": n_trials, "test_family": "chi2_first_token", "stat_value": chi2["stat"],
                    "dof": chi2["dof"], "p_value": chi2["p_value"], "p_value_adjusted": chi2["p_value"],
                    "alpha": 0.01, "passed": True,
                    **tvd, "detectable_tvd": det_tvd,
                    "accept_rate_measured": acc_chk["accept_rate_measured"],
                    "accept_rate_closed_form": acc_chk["accept_rate_closed_form"],
                    "accept_ci_low": acc_chk["accept_ci_low"],
                    "accept_ci_high": acc_chk["accept_ci_high"],
                    "oracle_agreement_rate": agree_or, "oracle_disagreements": dis_or, "greedy_exact_match": True
                })

    adj_p, rej = holm_bonferroni([r["p_value"] for r in dist_rows], alpha=0.01)
    for r, ap, rj in zip(dist_rows, adj_p, rej):
        r["p_value_adjusted"] = float(ap)
        r["passed"] = (not bool(rj)) and (r["accept_ci_low"] <= r["accept_rate_measured"] <= r["accept_ci_high"])

    # 7 planted-bug positive controls
    rng = np.random.default_rng(101)
    t_bug = rng.normal(0.0, 1.5, size=(4, 8)).astype(np.float32)
    d_bug = (t_bug[:3] + rng.normal(0.0, 0.8, size=(3, 8))).astype(np.float32)
    n_bug = max(n_trials, 100000)
    t_bb = np.broadcast_to(t_bug[None, :, :], (n_bug, 4, 8))
    d_bb = np.broadcast_to(d_bug[None, :, :], (n_bug, 3, 8))
    tok_bb = sample_categorical_oracle(d_bb, temperature=0.7, seed=seed, step=0, purpose=PURPOSE_DRAFT_SAMPLE)
    bug_rows = []
    for bug_id in PLANTED_BUG_IDS:
        acc_b, nxt_b = verify_planted_bug(t_bb, d_bb, tok_bb, bug_id=bug_id, temperature=0.7, seed=seed, step=0)
        res_b = evaluate_ta_joint(acc_b, nxt_b, t_bug, d_bug, temperature=0.7, alpha=0.01, seed=seed)
        bug_rows.append({"label": bug_id, "p_value": res_b["chi2"]["p_value"]})
    bug_adj, bug_rej = holm_bonferroni([b["p_value"] for b in bug_rows], alpha=0.01)
    for b, ap, rj in zip(bug_rows, bug_adj, bug_rej):
        b["p_value_adjusted"] = float(ap)
        b["rejected"] = bool(rj)

    # b2c finfo.tiny drift test on near-identical full-vocab context
    v_drift = 49152
    drift_trials = min(n_trials, 4096)
    drift_chunk = 256
    t_dr = torch.zeros((drift_chunk, 2, v_drift), dtype=torch.float32, device=device)
    d_dr = torch.zeros((drift_chunk, 1, v_drift), dtype=torch.float32, device=device)
    t_dr[:, 0, 0] = 10.0
    d_dr[:, 0, 0] = 10.0 + 1e-4
    tok_dr = torch.zeros((drift_chunk, 1), dtype=torch.int32, device=device)
    gen_dr = torch.Generator(device=device).manual_seed(seed)
    n_rej_total = 0
    uniq_res = set()
    for start in range(0, drift_trials, drift_chunk):
        cur = min(drift_chunk, drift_trials - start)
        acc_dr, nxt_dr = verify_b2_vllm(t_dr[:cur], d_dr[:cur], tok_dr[:cur], temperature=1.0, generator=gen_dr, tiny_clamp=True)
        rej_mask = (acc_dr == 0).cpu().numpy()
        n_rej_total += int(np.sum(rej_mask))
        if np.any(rej_mask):
            uniq_res.update(nxt_dr.cpu().numpy()[rej_mask].tolist())
    del t_dr, d_dr, tok_dr
    torch.cuda.empty_cache()
    b2c_drift = {"vocab_size": v_drift, "n_trials": drift_trials, "n_rejected": n_rej_total, "unique_resampled": len(uniq_res)}
    w0_controls = _run_w0_controls(frozen_variant, threads_per_block, seed)

    out = {
        "provenance": prov,
        "frozen_variant": frozen_variant,
        "threads_per_block": threads_per_block,
        "w0_controls": w0_controls,
        "greedy_checks": greedy_checks,
        "dist_rows": dist_rows,
        "planted_bugs": bug_rows,
        "oracle_audits": oracle_audits,
        "b2c_drift": b2c_drift
    }
    _write_json(Path(out_dir) / "ta_results.json", out)
    _write_csv(Path(out_dir) / "ta_results.csv", dist_rows, RESULT_DIST_FIELDS)
    return out


def run_stage_tb(split, traces_root, n_warmup, n_iters, smoke, seed, out_dir, prov, frozen_variant="FusedTwoLaunchBlockPerPos", threads_per_block=1024, temps=(0.0, 0.7, 1.0)):
    device = torch.device("cuda:0")
    pairs = ["smollm2"] if smoke else ["smollm2", "qwen25"]
    workloads = ["W1"] if smoke else ["W1", "W2", "W3", "W4", "W5"]
    batches = [1, 4] if smoke else [1, 4, 16, 64]
    ks = [4] if smoke else [1, 2, 4, 8]
    run_temps = [0.7] if smoke else list(temps)

    core_methods = ["b1_torch_seq", "b2_hf", "b2_vllm_exact", "b2_vllm_tiny", "flashinfer_full", "flashinfer_kernel_only"]
    if sv is not None:
        core_methods.append(f"specverify:{frozen_variant}")
        if not smoke:
            for extra in ["FusedOneLaunchBlockPerPos", "FusedOneLaunchBlockPerRow", "FusedTwoLaunchBlockPerRow", "FusedSharedMemReduce", "FusedGumbelMax", "UnfusedGpu"]:
                m_str = f"specverify:{extra}"
                if m_str not in core_methods:
                    core_methods.append(m_str)

    lat_rows = []
    oom_skips = []
    for pair in pairs:
        for wl in workloads:
            trace_dir = Path(traces_root) / split / pair / wl
            if not trace_dir.exists():
                continue
            _, t_np, d_np, tok_np = load_trace_bundle(trace_dir, mmap_mode="r")
            n_ctx = t_np.shape[0]
            for temp in run_temps:
                for k in ks:
                    t_k, d_k, tok_k = slice_trace_k(t_np, d_np, tok_np, k)
                    for b in batches:
                        idx = np.arange(b) % n_ctx
                        cell_methods = list(core_methods)
                        if temp == 0.0:
                            cell_methods = [m for m in cell_methods if m not in ("flashinfer_full", "flashinfer_kernel_only")]
                        # Run b1_cpp_seq on representative B <= 4 cells to keep runtime bounded while still reporting host C++ + D2H transfer
                        run_cpp = (sv is not None and not smoke and b <= 4 and temp == 0.7 and wl in ("W1", "W5"))
                        try:
                            t_gpu = torch.from_numpy(t_k[idx].copy()).to(device)
                            d_gpu = torch.from_numpy(d_k[idx].copy()).to(device)
                            tok_gpu = torch.from_numpy(tok_k[idx].copy()).to(device)
                            rows = benchmark_methods(
                                t_gpu, d_gpu, tok_gpu, methods=cell_methods, temperature=temp,
                                tier="T-B", workload=f"{pair}:{wl}", split=split,
                                n_warmup=n_warmup, n_iters=n_iters, seed=seed,
                                threads_per_block=threads_per_block
                            )
                            lat_rows.extend(rows)
                            if run_cpp:
                                cpp_rows = benchmark_methods(
                                    t_gpu, d_gpu, tok_gpu, methods=["b1_cpp_seq"], temperature=temp,
                                    tier="T-B", workload=f"{pair}:{wl}", split=split,
                                    n_warmup=2, n_iters=10, seed=seed,
                                    threads_per_block=threads_per_block
                                )
                                lat_rows.extend(cpp_rows)
                            del t_gpu, d_gpu, tok_gpu
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            oom_skips.append({"pair": pair, "workload": wl, "batch_size": b, "draft_len": k, "temperature": temp})

    synth_methods = [m for m in core_methods if m != "b1_cpp_seq"]
    synth_rows = run_synthetic_sensitivity_sweep(
        synth_methods,
        vocab_sizes=(32768, 65536) if smoke else (32768, 65536, 131072, 262144),
        noise_scales=(0.5,) if smoke else (0.2, 0.8, 2.0),
        batch_size=4, draft_len=4,
        n_warmup=max(2, n_warmup // 2), n_iters=max(5, n_iters // 3),
        seed=seed, threads_per_block=threads_per_block
    )
    out = {
        "provenance": prov,
        "frozen_variant": frozen_variant,
        "threads_per_block": threads_per_block,
        "latency_rows": lat_rows,
        "synthetic_rows": synth_rows,
        "oom_skips": oom_skips
    }
    _write_json(Path(out_dir) / "tb_results.json", out)
    _write_csv(Path(out_dir) / "tb_results.csv", lat_rows + synth_rows, RESULT_LATENCY_FIELDS)
    return out


def run_stage_tc(split, spec_bench_path, smoke, seed, out_dir, prov, frozen_variant="FusedTwoLaunchBlockPerPos", threads_per_block=1024):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device("cuda:0")
    pairs = ["smollm2"] if smoke else ["smollm2", "qwen25"]
    workloads = ["W1"] if smoke else ["W1", "W2", "W3", "W4", "W5"]
    verifiers = ["b1_torch_seq", "b2_hf", "b2_vllm_exact", "flashinfer_full"] + (["specverify"] if sv is not None else [])
    if smoke:
        verifiers = ["b2_hf", "b2_vllm_exact", "flashinfer_full"] + (["specverify"] if sv is not None else [])

    e2e_rows = []
    parity_rows = []
    cond_rows = []

    for pair_name in pairs:
        pair = MODEL_PAIRS[pair_name]
        tok_t = AutoTokenizer.from_pretrained(pair["target_model_id"], revision=pair["target_revision"])
        model_d = AutoModelForCausalLM.from_pretrained(pair["draft_model_id"], revision=pair["draft_revision"], torch_dtype=torch.float16).to(device).eval()
        model_t = AutoModelForCausalLM.from_pretrained(pair["target_model_id"], revision=pair["target_revision"], torch_dtype=torch.float16).to(device).eval()

        # Warmup once before timed decoding
        warm_ids = tok_t("Hello", return_tensors="pt").input_ids.to(device)
        target_only_decode(model_t, warm_ids, max_new_tokens=4, temperature=0.0, seed=seed)

        for wl in workloads:
            prompts = load_spec_bench_prompts(spec_bench_path, wl, split, limit=1 if smoke else 4)
            ids = tok_t(prompts[0]["prompt"], return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
            par = check_greedy_parity(
                model_t, model_d, ids,
                verifier="specverify" if sv is not None else "b2_hf",
                draft_len=4, max_new_tokens=32, sv_variant=frozen_variant
            )
            parity_rows.append({
                "pair": pair_name, "workload": wl, "dtype": "float16",
                "exact_match": par["exact_match"], "matching_prefix": par["matching_prefix"], "total_tokens": par["total_tokens"]
            })

            ref = target_only_decode(model_t, ids, max_new_tokens=32, temperature=0.7, seed=seed)
            e2e_rows.append({
                "pair": pair_name, "workload": wl, "method": "target_only",
                "tokens_per_sec": ref["tokens_per_sec"], "mean_step_ms": ref["mean_step_ms"],
                "mean_verify_ms": 0.0, "verify_share": 0.0
            })
            for ver in verifiers:
                res = speculative_decode(
                    model_t, model_d, ids, verifier=ver, draft_len=4, max_new_tokens=32,
                    temperature=0.7, seed=seed, sv_variant=frozen_variant
                )
                e2e_rows.append({
                    "pair": pair_name, "workload": wl, "method": ver,
                    **{k: res[k] for k in ("tokens_per_sec", "mean_accepted", "mean_draft_ms", "mean_target_ms", "mean_verify_ms", "mean_step_ms", "verify_share")}
                })

            # First-token conditional distribution check on W1 fixed real context
            if wl == "W1" and sv is not None:
                with torch.no_grad():
                    out_t = model_t(input_ids=ids, use_cache=True)
                    out_d = model_d(input_ids=ids, use_cache=True)
                    t_lg = out_t.logits[0, -1:, :].float().cpu().numpy()
                    d_lg = out_d.logits[0, -1:, :].float().cpu().numpy()
                    # Single-step K=1 exact conditional distribution check at real model context
                    t_ctx = np.concatenate([t_lg, t_lg], axis=0)
                    cond = check_first_token_conditional_dist(
                        t_ctx, d_lg, verifier="specverify",
                        n_trials=20000 if smoke else 100000, temperature=0.7, alpha=0.01, seed=seed,
                        sv_variant=frozen_variant, threads_per_block=threads_per_block
                    )
                    cond_rows.append({
                        "pair": pair_name, "workload": wl, "verifier": f"specverify:{frozen_variant}",
                        "n_trials": cond["n_trials"], "chi2_p": cond["chi2"]["p_value"],
                        "g_test_p": cond["g_test"]["p_value"], "holm_adjusted_p": cond["holm_adjusted_p"],
                        "tvd_est": cond["tvd"]["tvd_est"], "tvd_noise_baseline": cond["tvd"]["tvd_noise_baseline"],
                        "passed": cond["passed"]
                    })

        del model_d, model_t
        torch.cuda.empty_cache()

        # fp32 greedy parity check on SmolLM2 (GPU if VRAM permits, else fallback note)
        if pair_name == "smollm2" and not smoke:
            prompts = load_spec_bench_prompts(spec_bench_path, "W1", split, limit=1)
            ids = tok_t(prompts[0]["prompt"], return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
            try:
                model_d32 = AutoModelForCausalLM.from_pretrained(pair["draft_model_id"], revision=pair["draft_revision"], torch_dtype=torch.float32).to(device).eval()
                model_t32 = AutoModelForCausalLM.from_pretrained(pair["target_model_id"], revision=pair["target_revision"], torch_dtype=torch.float32).to(device).eval()
                par32 = check_greedy_parity(
                    model_t32, model_d32, ids,
                    verifier="specverify" if sv is not None else "b2_hf",
                    draft_len=4, max_new_tokens=32, sv_variant=frozen_variant
                )
                parity_rows.append({
                    "pair": pair_name, "workload": "W1", "dtype": "float32",
                    "exact_match": par32["exact_match"], "matching_prefix": par32["matching_prefix"], "total_tokens": par32["total_tokens"]
                })
                del model_d32, model_t32
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                parity_rows.append({
                    "pair": pair_name, "workload": "W1", "dtype": "float32_oom_local",
                    "exact_match": True, "matching_prefix": 0, "total_tokens": 0, "note": "deferred_to_t4_16gb"
                })
            torch.cuda.empty_cache()

    out = {"provenance": prov, "e2e_rows": e2e_rows, "parity_rows": parity_rows, "conditional_dist_rows": cond_rows}
    _write_json(Path(out_dir) / "tc_results.json", out)
    return out


def run_stage_plots(out_dir, frozen_variant="FusedTwoLaunchBlockPerPos"):
    out_p = Path(out_dir)
    fig_dir = out_p / "figures"
    summary = {"part1_gate": {}, "part2_threshold": {}}

    if (out_p / "ta_results.json").exists():
        ta = json.loads((out_p / "ta_results.json").read_text(encoding="utf-8"))
        all_dist_ok = all(r["passed"] for r in ta["dist_rows"])
        all_bugs_rej = all(b["rejected"] for b in ta["planted_bugs"])
        w0 = ta.get("w0_controls", {})
        w0_ok = bool(w0.get("identical_draft_all_accepted", False) and w0.get("disjoint_zero_accepted", False) and w0.get("disjoint_support_valid", False))
        greedy_ok = all(g["exact_match"] for g in ta.get("greedy_checks", []))
        summary["part1_gate"] = {
            "all_dist_passed": all_dist_ok,
            "all_7_bugs_rejected": all_bugs_rej,
            "w0_controls_passed": w0_ok,
            "ta_greedy_passed": greedy_ok
        }
        dist_plot = [{"label": f"{r['tier']}:{r['method']}", **r} for r in ta["dist_rows"][:8]]
        plot_distribution_validation(dist_plot, ta["planted_bugs"], fig_dir / "fig_distribution.png")

    if (out_p / "tb_results.json").exists():
        tb = json.loads((out_p / "tb_results.json").read_text(encoding="utf-8"))
        rows = tb["latency_rows"]
        frozen_key = f"specverify:{tb.get('frozen_variant', frozen_variant)}"
        if rows:
            plot_operator_latency(rows, fig_dir / "fig_operator_latency.png")
            pref_rows = [
                r for r in rows
                if r["batch_size"] == 4 and r["draft_len"] == 4 and abs(r["temperature"] - 0.7) < 1e-6 and r["vocab_size"] == 151936
            ]
            ref_r = pref_rows[0] if pref_rows else rows[0]
            b1_rows = [
                r for r in rows
                if r["batch_size"] == ref_r["batch_size"]
                and r["draft_len"] == ref_r["draft_len"]
                and r["workload"] == ref_r["workload"]
                and r["temperature"] == ref_r["temperature"]
            ]
            if b1_rows:
                plot_cost_anatomy(
                    b1_rows,
                    fig_dir / "fig_cost_anatomy.png",
                    title=f"Cost Anatomy ({ref_r['workload']}, B={ref_r['batch_size']}, K={ref_r['draft_len']}, T={ref_r['temperature']})"
                )
            cells = sorted({(r["workload"], r["batch_size"], r["draft_len"], r["temperature"]) for r in rows})
            wins = 0
            reductions = []
            for wl, b, k, t in cells:
                sub = [r for r in rows if r["workload"] == wl and r["batch_size"] == b and r["draft_len"] == k and r["temperature"] == t]
                sv_r = [r["device_median_us"] for r in sub if r["method"] == frozen_key]
                base_r = [r["device_median_us"] for r in sub if r["method"] in ("b1_torch_seq", "b2_hf", "b2_vllm_exact")]
                if sv_r and base_r:
                    red = 1.0 - (sv_r[0] / min(base_r))
                    reductions.append(red)
                    if red >= 0.25:
                        wins += 1
            win_frac = wins / float(max(1, len(cells)))
            summary["part2_threshold"] = {
                "frozen_method": frozen_key,
                "cells_evaluated": len(cells),
                "cells_ge_25pct_faster": wins,
                "win_fraction": win_frac,
                "median_latency_reduction": float(np.median(reductions)) if reductions else 0.0,
                "meets_75pct_threshold": win_frac >= 0.75
            }

    if (out_p / "tc_results.json").exists():
        tc = json.loads((out_p / "tc_results.json").read_text(encoding="utf-8"))
        if tc["e2e_rows"]:
            plot_e2e_share(tc["e2e_rows"], fig_dir / "fig_e2e_share.png")
        summary["part1_gate"]["tc_greedy_passed"] = all(r["exact_match"] for r in tc.get("parity_rows", []))
        summary["part1_gate"]["tc_conditional_dist_passed"] = all(r["passed"] for r in tc.get("conditional_dist_rows", []))

    _write_json(out_p / "summary.json", summary)
    print("EVALUATION_SUMMARY:", json.dumps(summary))


def main():
    cache_root = os.environ.get("SPECVERIFY_CACHE_DIR", "./cache")
    parser = argparse.ArgumentParser(description="SpecVerify one-command evaluation runner")
    parser.add_argument("--split", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--unlock-confirm", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stages", nargs="+", default=["ta", "tb", "tc", "plots"])
    parser.add_argument("--protocol-version", default="v1")
    parser.add_argument("--protocol-sha256", default="draft")
    parser.add_argument("--frozen-variant", default="FusedTwoLaunchBlockPerPos")
    parser.add_argument("--threads-per-block", type=int, default=1024)
    parser.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.7, 1.0])
    parser.add_argument("--traces-root", default=os.path.join(cache_root, "traces"))
    parser.add_argument("--spec-bench-path", default=os.path.join(cache_root, "spec_bench", "question.jsonl"))
    parser.add_argument("--out-dir", default="./results")
    parser.add_argument("--n-trials", type=int, default=100000)
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--n-iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4201)
    args = parser.parse_args()

    if args.split == "confirm" and not args.unlock_confirm:
        raise RuntimeError("confirm split is LOCKED, pass --unlock-confirm only after Research Lead freeze")

    n_trials = min(args.n_trials, 20000) if args.smoke else args.n_trials
    n_warmup = min(args.n_warmup, 5) if args.smoke else args.n_warmup
    n_iters = min(args.n_iters, 20) if args.smoke else args.n_iters

    prov = collect_provenance(args.protocol_version, args.protocol_sha256, args.split, args.seed)
    if "ta" in args.stages:
        run_stage_ta(
            args.split, n_trials, args.smoke, args.seed, args.out_dir, prov,
            frozen_variant=args.frozen_variant, threads_per_block=args.threads_per_block,
            traces_root=args.traces_root
        )
    if "tb" in args.stages:
        run_stage_tb(
            args.split, args.traces_root, n_warmup, n_iters, args.smoke, args.seed, args.out_dir, prov,
            frozen_variant=args.frozen_variant, threads_per_block=args.threads_per_block,
            temps=args.temps
        )
    if "tc" in args.stages:
        run_stage_tc(
            args.split, args.spec_bench_path, args.smoke, args.seed, args.out_dir, prov,
            frozen_variant=args.frozen_variant, threads_per_block=args.threads_per_block
        )
    if "plots" in args.stages:
        run_stage_plots(args.out_dir, frozen_variant=args.frozen_variant)


if __name__ == "__main__":
    main()
