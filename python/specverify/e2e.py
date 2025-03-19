import numpy as np
import torch

from specverify.baselines import verify_b1_sequential, verify_b2_hf, verify_b2_vllm
from specverify.flashinfer_check import verify_flashinfer
from specverify.oracle import softmax_lse
from specverify.stats import chi_square_test, g_test, holm_bonferroni, tvd_with_ci

try:
    import _specverify as sv
except ImportError:
    sv = None


def _run_verifier(verifier, t_logits, d_logits, d_tokens, temperature, generator, sv_variant="FusedTwoLaunchBlockPerRow", threads_per_block=256, row_indices=None, seed=0, step=0, row_offset=0):
    if verifier == "b1_torch_seq":
        return verify_b1_sequential(t_logits, d_logits, d_tokens, temperature=temperature, generator=generator)
    if verifier == "b2_hf":
        return verify_b2_hf(t_logits, d_logits, d_tokens, temperature=temperature, generator=generator)
    if verifier == "b2_vllm_exact":
        return verify_b2_vllm(t_logits, d_logits, d_tokens, temperature=temperature, generator=generator, tiny_clamp=False)
    if verifier == "b2_vllm_tiny":
        return verify_b2_vllm(t_logits, d_logits, d_tokens, temperature=temperature, generator=generator, tiny_clamp=True)
    if verifier == "flashinfer_full":
        return verify_flashinfer(t_logits, d_logits, d_tokens, temperature=temperature, generator=generator)
    if verifier == "specverify":
        if sv is None:
            raise RuntimeError("_specverify extension not available")
        num_ctx = t_logits.shape[0]
        b, k = d_tokens.shape
        v = t_logits.shape[-1]
        device = t_logits.device
        dt = sv.DType.F16 if t_logits.dtype == torch.float16 else (sv.DType.BF16 if t_logits.dtype == torch.bfloat16 else sv.DType.F32)
        var = getattr(sv.KernelVariant, sv_variant)
        ws_b = sv.verify_workspace_bytes(
            num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
            dtype=dt, variant=var, threads_per_block=threads_per_block
        ) if hasattr(sv, "verify_workspace_bytes") else 0
        ws = torch.empty((max(1, ws_b),), dtype=torch.uint8, device=device)
        acc = torch.empty((b,), dtype=torch.int32, device=device)
        nxt = torch.empty((b,), dtype=torch.int32, device=device)
        row_idx_ptr = row_indices.data_ptr() if row_indices is not None else 0
        st = sv.verify(
            t_logits.data_ptr(), d_logits.data_ptr(), d_tokens.data_ptr(),
            acc.data_ptr(), nxt.data_ptr(),
            num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
            dtype=dt, temperature=float(temperature),
            seed=int(seed), step=int(step), row_offset=int(row_offset),
            variant=var, threads_per_block=int(threads_per_block),
            row_indices_ptr=row_idx_ptr,
            workspace_ptr=ws.data_ptr() if ws_b > 0 else 0,
            workspace_size=ws_b,
            stream_ptr=torch.cuda.current_stream(device).cuda_stream
        )
        if st != sv.Status.Ok:
            raise RuntimeError(f"sv.verify failed: {sv.status_string(st)}")
        return acc, nxt
    raise ValueError(f"unknown verifier: {verifier}")


@torch.no_grad()
def target_only_decode(model_t, input_ids, max_new_tokens=64, temperature=0.0, seed=4201):
    device = input_ids.device
    gen = torch.Generator(device=device).manual_seed(seed)
    out = model_t(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :]
    generated = []
    step_ms = []

    for _ in range(max_new_tokens):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        if float(temperature) == 0.0:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits.float() / float(temperature), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        tok_id = int(nxt.item())
        generated.append(tok_id)
        if len(generated) >= max_new_tokens:
            ev1.record()
            ev1.synchronize()
            step_ms.append(float(ev0.elapsed_time(ev1)))
            break
        out = model_t(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        ev1.record()
        ev1.synchronize()
        step_ms.append(float(ev0.elapsed_time(ev1)))

    total_ms = sum(step_ms)
    return {
        "tokens": generated,
        "tokens_per_sec": (len(generated) / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
        "mean_step_ms": float(np.mean(step_ms)) if step_ms else 0.0
    }


@torch.no_grad()
def speculative_decode(model_t, model_d, input_ids, verifier="b2_hf", draft_len=4, max_new_tokens=64, temperature=0.0, seed=4201, sv_variant="FusedTwoLaunchBlockPerRow", threads_per_block=256):
    device = input_ids.device
    gen = torch.Generator(device=device).manual_seed(seed)
    vocab_size = model_t.config.vocab_size

    prefix = input_ids[:, :-1]
    pending_tok = input_ids[:, -1:]
    if prefix.shape[1] > 0:
        out_t_pre = model_t(input_ids=prefix, use_cache=True)
        out_d_pre = model_d(input_ids=prefix, use_cache=True)
        past_t = out_t_pre.past_key_values
        past_d = out_d_pre.past_key_values
    else:
        past_t = None
        past_d = None

    committed_len = input_ids.shape[1]
    generated = []
    draft_ms_list = []
    target_ms_list = []
    verify_ms_list = []
    step_ms_list = []
    accepted_list = []
    step_idx = 0

    while len(generated) < max_new_tokens:
        ev_step0 = torch.cuda.Event(enable_timing=True)
        ev_d0 = torch.cuda.Event(enable_timing=True)
        ev_d1 = torch.cuda.Event(enable_timing=True)
        ev_t0 = torch.cuda.Event(enable_timing=True)
        ev_t1 = torch.cuda.Event(enable_timing=True)
        ev_v0 = torch.cuda.Event(enable_timing=True)
        ev_v1 = torch.cuda.Event(enable_timing=True)

        ev_step0.record()
        ev_d0.record()
        d_logits_list = []
        d_toks_list = []
        cur_in = pending_tok
        for _ in range(draft_len):
            out_d = model_d(input_ids=cur_in, past_key_values=past_d, use_cache=True)
            past_d = out_d.past_key_values
            lg = out_d.logits[:, -1, :vocab_size]
            d_logits_list.append(lg)
            if float(temperature) == 0.0:
                nxt = torch.argmax(lg, dim=-1, keepdim=True)
            else:
                pr = torch.softmax(lg.float() / float(temperature), dim=-1)
                nxt = torch.multinomial(pr, num_samples=1, generator=gen)
            d_toks_list.append(nxt)
            cur_in = nxt
        d_logits = torch.stack(d_logits_list, dim=1)
        d_tokens = torch.cat(d_toks_list, dim=1).to(torch.int32)
        ev_d1.record()

        ev_t0.record()
        t_in = torch.cat([pending_tok, d_tokens.long()], dim=1)
        out_t = model_t(input_ids=t_in, past_key_values=past_t, use_cache=True)
        past_t = out_t.past_key_values
        t_logits = out_t.logits[:, :, :vocab_size]
        ev_t1.record()

        ev_v0.record()
        acc_t, nxt_t = _run_verifier(
            verifier, t_logits, d_logits, d_tokens, temperature, gen,
            sv_variant=sv_variant, threads_per_block=threads_per_block,
            seed=seed, step=step_idx
        )
        ev_v1.record()
        ev_v1.synchronize()

        n_acc = int(acc_t.item())
        nxt_id = int(nxt_t.item())
        emitted = d_tokens[0, :n_acc].tolist() + [nxt_id]
        generated.extend(emitted)
        accepted_list.append(n_acc)

        new_cache_len = committed_len + n_acc
        # past_d only processed [pending_tok, d_0..d_{K-2}], so feed d_{K-1} when all K are accepted
        if n_acc == draft_len:
            out_d_last = model_d(input_ids=d_tokens[:, -1:].long(), past_key_values=past_d, use_cache=True)
            past_d = out_d_last.past_key_values
        past_t.crop(new_cache_len)
        past_d.crop(new_cache_len)
        committed_len = new_cache_len + 1
        pending_tok = torch.tensor([[nxt_id]], dtype=torch.long, device=device)
        step_idx += 1

        d_ms = float(ev_d0.elapsed_time(ev_d1))
        t_ms = float(ev_t0.elapsed_time(ev_t1))
        v_ms = float(ev_v0.elapsed_time(ev_v1))
        s_ms = float(ev_step0.elapsed_time(ev_v1))
        draft_ms_list.append(d_ms)
        target_ms_list.append(t_ms)
        verify_ms_list.append(v_ms)
        step_ms_list.append(s_ms)

    generated = generated[:max_new_tokens]
    total_ms = sum(step_ms_list)
    mean_step = float(np.mean(step_ms_list))
    mean_verify = float(np.mean(verify_ms_list))
    return {
        "tokens": generated,
        "tokens_per_sec": (len(generated) / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
        "mean_accepted": float(np.mean(accepted_list)),
        "mean_draft_ms": float(np.mean(draft_ms_list)),
        "mean_target_ms": float(np.mean(target_ms_list)),
        "mean_verify_ms": mean_verify,
        "mean_step_ms": mean_step,
        "verify_share": (mean_verify / mean_step) if mean_step > 0 else 0.0,
        "past_t_len": past_t.get_seq_length() if past_t is not None else 0,
        "past_d_len": past_d.get_seq_length() if past_d is not None else 0
    }


def check_greedy_parity(model_t, model_d, input_ids, verifier="b2_hf", draft_len=4, max_new_tokens=32, sv_variant="FusedTwoLaunchBlockPerRow"):
    ref = target_only_decode(model_t, input_ids, max_new_tokens=max_new_tokens, temperature=0.0)
    spec = speculative_decode(model_t, model_d, input_ids, verifier=verifier, draft_len=draft_len, max_new_tokens=max_new_tokens, temperature=0.0, sv_variant=sv_variant)
    matches = [a == b for a, b in zip(ref["tokens"], spec["tokens"])]
    return {
        "exact_match": all(matches) and len(ref["tokens"]) == len(spec["tokens"]),
        "matching_prefix": sum(1 for m in matches if m),
        "total_tokens": len(ref["tokens"]),
        "target_tokens": ref["tokens"],
        "spec_tokens": spec["tokens"]
    }


def check_first_token_conditional_dist(target_logits_1d, draft_logits_1d, verifier="b2_hf", n_trials=100000, temperature=0.7, alpha=0.01, seed=4201, sv_variant="FusedTwoLaunchBlockPerRow", threads_per_block=256):
    device = torch.device("cuda:0")
    t_gpu = torch.from_numpy(target_logits_1d).to(device=device, dtype=torch.float32)
    d_gpu = torch.from_numpy(draft_logits_1d).to(device=device, dtype=torch.float32)
    k, v = d_gpu.shape
    gen = torch.Generator(device=device).manual_seed(seed)

    q_probs = torch.softmax(d_gpu.float() / float(temperature), dim=-1)
    d_tokens = torch.multinomial(q_probs, num_samples=n_trials, replacement=True, generator=gen).t().contiguous().to(torch.int32)

    if verifier == "specverify":
        t_ctx = t_gpu.unsqueeze(0).contiguous()
        d_ctx = d_gpu.unsqueeze(0).contiguous()
        chunk = min(65536, n_trials)
        row_idx_buf = torch.zeros((chunk,), dtype=torch.int32, device=device)
        acc_parts = []
        nxt_parts = []
        for start in range(0, n_trials, chunk):
            cur = min(chunk, n_trials - start)
            acc_c, nxt_c = _run_verifier(
                verifier, t_ctx, d_ctx, d_tokens[start:start + cur], temperature, gen,
                sv_variant=sv_variant, threads_per_block=threads_per_block,
                row_indices=row_idx_buf[:cur], seed=seed, step=0, row_offset=start
            )
            acc_parts.append(acc_c)
            nxt_parts.append(nxt_c)
        acc = torch.cat(acc_parts, dim=0)
        nxt = torch.cat(nxt_parts, dim=0)
    else:
        t_b = t_gpu.unsqueeze(0).expand(n_trials, k + 1, v)
        d_b = d_gpu.unsqueeze(0).expand(n_trials, k, v)
        acc, nxt = _run_verifier(verifier, t_b, d_b, d_tokens, temperature, gen)

    acc_np = acc.cpu().numpy()
    nxt_np = nxt.cpu().numpy()
    first_tok = np.where(acc_np >= 1, d_tokens[:, 0].cpu().numpy(), nxt_np)
    obs = np.bincount(first_tok, minlength=v)
    p0, _ = softmax_lse(target_logits_1d[0], temperature)

    chi2 = chi_square_test(obs, p0)
    gtest = g_test(obs, p0)
    tvd = tvd_with_ci(obs, p0, ci_level=1.0 - alpha, seed=seed)
    adj, rej = holm_bonferroni([chi2["p_value"], gtest["p_value"]], alpha=alpha)
    return {
        "n_trials": n_trials,
        "chi2": chi2,
        "g_test": gtest,
        "tvd": tvd,
        "holm_adjusted_p": adj.tolist(),
        "passed": not bool(np.any(rej))
    }
