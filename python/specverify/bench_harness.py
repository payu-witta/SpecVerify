import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from specverify.baselines import verify_b1_sequential, verify_b2_hf, verify_b2_vllm
from specverify.flashinfer_check import verify_flashinfer, verify_flashinfer_from_probs
from specverify.schema import validate_provenance
from specverify.traces import git_head_commit

try:
    import _specverify as sv
except ImportError:
    sv = None


def _torch_dtype_to_sv(dtype):
    if sv is None:
        return None
    if dtype == torch.float32:
        return sv.DType.F32
    if dtype == torch.float16:
        return sv.DType.F16
    if dtype == torch.bfloat16:
        return sv.DType.BF16
    raise ValueError(f"unsupported dtype: {dtype}")


def _elem_bytes(dtype):
    if dtype == torch.float32:
        return 4
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    raise ValueError(f"unsupported dtype: {dtype}")


def _query_driver_version():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL
        )
        line = out.strip().splitlines()[0].strip()
        return line if line else "unknown"
    except Exception:
        return "unknown"


def collect_provenance(protocol_version, protocol_sha256, split, seed, git_commit=None):
    device = torch.cuda.current_device() if torch.cuda.is_available() else 0
    props = torch.cuda.get_device_properties(device) if torch.cuda.is_available() else None
    prov = {
        "schema_version": 1,
        "protocol_version": protocol_version,
        "protocol_sha256": protocol_sha256,
        "actual_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit or git_head_commit(),
        "gpu_name": props.name if props else "cpu",
        "compute_cap": f"sm_{props.major}{props.minor}" if props else "none",
        "driver_version": _query_driver_version(),
        "cuda_version": torch.version.cuda or "none",
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "split": split,
        "seed": int(seed)
    }
    validate_provenance(prov)
    return prov


def _summary_stats(arr_us):
    a = np.asarray(arr_us, dtype=np.float64)
    med = float(np.median(a))
    p99 = float(np.percentile(a, 99))
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25))
    return med, p99, iqr


def _build_method_runner(method, target_logits, draft_logits, draft_tokens, temperature, generator, sv_variant=None, threads_per_block=256, row_indices=None):
    num_ctx = target_logits.shape[0]
    b, k = draft_tokens.shape
    v = target_logits.shape[-1]
    device = target_logits.device

    if method in ("b1_torch_seq", "b2_hf", "b2_vllm_exact", "b2_vllm_tiny", "flashinfer_full"):
        t_in = target_logits[row_indices.long()] if row_indices is not None else target_logits
        d_in = draft_logits[row_indices.long()] if row_indices is not None else draft_logits
        fn_map = {
            "b1_torch_seq": lambda: verify_b1_sequential(t_in, d_in, draft_tokens, temperature=temperature, generator=generator),
            "b2_hf": lambda: verify_b2_hf(t_in, d_in, draft_tokens, temperature=temperature, generator=generator),
            "b2_vllm_exact": lambda: verify_b2_vllm(t_in, d_in, draft_tokens, temperature=temperature, generator=generator, tiny_clamp=False),
            "b2_vllm_tiny": lambda: verify_b2_vllm(t_in, d_in, draft_tokens, temperature=temperature, generator=generator, tiny_clamp=True),
            "flashinfer_full": lambda: verify_flashinfer(t_in, d_in, draft_tokens, temperature=temperature, generator=generator)
        }
        return fn_map[method], 0, None, None

    if method == "flashinfer_kernel_only":
        t_in = target_logits[row_indices.long()] if row_indices is not None else target_logits
        d_in = draft_logits[row_indices.long()] if row_indices is not None else draft_logits
        inv_t = 1.0 / float(temperature)
        t_probs = torch.softmax(t_in.float() * inv_t, dim=-1)
        d_probs = torch.softmax(d_in.float() * inv_t, dim=-1)
        u_samples = torch.rand((b, k + 1), device=device, dtype=torch.float32, generator=generator)

        def _run_fi_kernel():
            acc, nxt, _, _ = verify_flashinfer_from_probs(d_probs, draft_tokens, u_samples, t_probs)
            return acc, nxt

        return _run_fi_kernel, 0, None, None

    if method.startswith("specverify:") or method == "b1_cpp_seq":
        if sv is None:
            raise RuntimeError("_specverify extension is not available")
        variant_name = "HostSequentialCpp" if method == "b1_cpp_seq" else method.split(":", 1)[1]
        if sv_variant is None:
            sv_variant = getattr(sv.KernelVariant, variant_name)
        sv_dtype = _torch_dtype_to_sv(target_logits.dtype)
        row_idx_ptr = row_indices.data_ptr() if row_indices is not None else 0

        if method == "b1_cpp_seq":
            t_cpu = torch.empty_like(target_logits, device="cpu", pin_memory=True)
            d_cpu = torch.empty_like(draft_logits, device="cpu", pin_memory=True)
            tok_cpu = torch.empty_like(draft_tokens, device="cpu", pin_memory=True)
            idx_cpu = torch.empty_like(row_indices, device="cpu", pin_memory=True) if row_indices is not None else None
            acc_cpu = torch.empty((b,), dtype=torch.int32, device="cpu", pin_memory=True)
            nxt_cpu = torch.empty((b,), dtype=torch.int32, device="cpu", pin_memory=True)
            acc_gpu = torch.empty((b,), dtype=torch.int32, device=device)
            nxt_gpu = torch.empty((b,), dtype=torch.int32, device=device)

            def _run_cpp():
                t_cpu.copy_(target_logits)
                d_cpu.copy_(draft_logits)
                tok_cpu.copy_(draft_tokens)
                if idx_cpu is not None:
                    idx_cpu.copy_(row_indices)
                st = sv.verify(
                    t_cpu.data_ptr(), d_cpu.data_ptr(), tok_cpu.data_ptr(),
                    acc_cpu.data_ptr(), nxt_cpu.data_ptr(),
                    num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
                    dtype=sv_dtype, temperature=float(temperature),
                    variant=sv_variant, row_indices_ptr=idx_cpu.data_ptr() if idx_cpu is not None else 0, stream_ptr=0
                )
                if st != sv.Status.Ok:
                    raise RuntimeError(f"sv.verify failed: {sv.status_string(st)}")
                acc_gpu.copy_(acc_cpu)
                nxt_gpu.copy_(nxt_cpu)
                return acc_gpu, nxt_gpu

            def _measure_xfer():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                t_cpu.copy_(target_logits)
                d_cpu.copy_(draft_logits)
                tok_cpu.copy_(draft_tokens)
                if idx_cpu is not None:
                    idx_cpu.copy_(row_indices)
                acc_gpu.copy_(acc_cpu)
                nxt_gpu.copy_(nxt_cpu)
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) * 1e6

            def _measure_host_compute():
                t0 = time.perf_counter()
                st = sv.verify(
                    t_cpu.data_ptr(), d_cpu.data_ptr(), tok_cpu.data_ptr(),
                    acc_cpu.data_ptr(), nxt_cpu.data_ptr(),
                    num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
                    dtype=sv_dtype, temperature=float(temperature),
                    variant=sv_variant, row_indices_ptr=idx_cpu.data_ptr() if idx_cpu is not None else 0, stream_ptr=0
                )
                if st != sv.Status.Ok:
                    raise RuntimeError(f"sv.verify failed: {sv.status_string(st)}")
                return (time.perf_counter() - t0) * 1e6

            return _run_cpp, 0, _measure_xfer, _measure_host_compute

        ws_bytes = sv.verify_workspace_bytes(
            num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
            dtype=sv_dtype, variant=sv_variant, threads_per_block=int(threads_per_block)
        ) if hasattr(sv, "verify_workspace_bytes") else 0
        ws = torch.empty((max(1, ws_bytes),), dtype=torch.uint8, device=device)
        acc_out = torch.empty((b,), dtype=torch.int32, device=device)
        nxt_out = torch.empty((b,), dtype=torch.int32, device=device)

        def _run_sv():
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            kwargs = dict(
                num_contexts=num_ctx, batch_size=b, draft_len=k, vocab_size=v,
                dtype=sv_dtype, temperature=float(temperature),
                variant=sv_variant, threads_per_block=int(threads_per_block),
                row_indices_ptr=row_idx_ptr, stream_ptr=stream_ptr
            )
            if ws_bytes > 0:
                kwargs["workspace_ptr"] = ws.data_ptr()
                kwargs["workspace_size"] = ws_bytes
            st = sv.verify(
                target_logits.data_ptr(), draft_logits.data_ptr(), draft_tokens.data_ptr(),
                acc_out.data_ptr(), nxt_out.data_ptr(), **kwargs
            )
            if st != sv.Status.Ok:
                raise RuntimeError(f"sv.verify failed: {sv.status_string(st)}")
            return acc_out, nxt_out

        return _run_sv, int(ws_bytes), None, None

    raise ValueError(f"unknown method: {method}")


_LAUNCH_COUNT_CACHE = {}


def benchmark_methods(target_logits, draft_logits, draft_tokens, methods, temperature=0.7, tier="T-B", workload="W1", split="dev", n_warmup=20, n_iters=100, seed=4201, threads_per_block=256, row_indices=None):
    b, k = draft_tokens.shape
    v = target_logits.shape[-1]
    device = target_logits.device
    gen = torch.Generator(device=device).manual_seed(seed)

    runners = {}
    ws_map = {}
    xfer_fn_map = {}
    host_compute_fn_map = {}
    for m in methods:
        fn, ws_b, xfer_fn, hc_fn = _build_method_runner(
            m, target_logits, draft_logits, draft_tokens, temperature, gen,
            threads_per_block=threads_per_block, row_indices=row_indices
        )
        runners[m] = fn
        ws_map[m] = ws_b
        xfer_fn_map[m] = xfer_fn
        host_compute_fn_map[m] = hc_fn

    # warmup
    for _ in range(n_warmup):
        for m in methods:
            runners[m]()
    torch.cuda.synchronize()

    # measure transient bytes and kernel launches once per method (cache launch count per shape)
    transient_map = {}
    launches_map = {}
    for m in methods:
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
        cache_key = (m, int(k), float(temperature) == 0.0)
        if cache_key in _LAUNCH_COUNT_CACHE:
            acc, _ = runners[m]()
            torch.cuda.synchronize()
            launches_map[m] = _LAUNCH_COUNT_CACHE[cache_key]
        else:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                acc, _ = runners[m]()
                torch.cuda.synchronize()
            cuda_ev_cnt = sum(e.count for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA and e.count > 0)
            if cuda_ev_cnt == 0:
                cuda_ev_cnt = sum(1 for e in prof.events() if "cudaLaunchKernel" in e.name)
            launches_map[m] = int(cuda_ev_cnt)
            _LAUNCH_COUNT_CACHE[cache_key] = int(cuda_ev_cnt)
        peak_mem = torch.cuda.max_memory_allocated(device)
        transient_map[m] = max(0, int(peak_mem - base_mem)) + ws_map[m]

    dev_times = {m: [] for m in methods}
    wall_times = {m: [] for m in methods}
    last_acc = {}

    for it in range(n_iters):
        order = methods if (it % 2 == 0) else list(reversed(methods))
        for m in order:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start_ev.record()
            acc, _ = runners[m]()
            end_ev.record()
            end_ev.synchronize()
            t1 = time.perf_counter()
            dev_times[m].append(float(start_ev.elapsed_time(end_ev)) * 1000.0)
            wall_times[m].append((t1 - t0) * 1e6)
            last_acc[m] = acc

    eb = _elem_bytes(target_logits.dtype)
    min_read = int(b * ((k + 1) * v + k * v) * eb + b * k * 4)
    prob_bytes = int(b * ((k + 1) * v + k * v) * 4)
    dtype_str = str(target_logits.dtype).replace("torch.", "")

    rows = []
    for m in methods:
        d_med, d_p99, d_iqr = _summary_stats(dev_times[m])
        w_med, w_p99, w_iqr = _summary_stats(wall_times[m])
        mean_emit = float(last_acc[m].float().mean().item()) + 1.0
        xfer_us = 0.0
        if callable(xfer_fn_map[m]):
            xfer_us = float(np.median([xfer_fn_map[m]() for _ in range(10)]))
        hc_us = 0.0
        if callable(host_compute_fn_map[m]):
            hc_us = float(np.median([host_compute_fn_map[m]() for _ in range(10)]))

        if m.startswith("specverify:Fused") or m == "b1_cpp_seq":
            est_read = int(min_read + b * 2 * v * eb)
        elif m == "flashinfer_kernel_only":
            est_read = prob_bytes
        else:
            est_read = int(min_read + 2 * prob_bytes)

        rows.append({
            "tier": tier,
            "workload": workload,
            "split": split,
            "method": m,
            "dtype": dtype_str,
            "vocab_size": int(v),
            "draft_len": int(k),
            "batch_size": int(b),
            "temperature": float(temperature),
            "n_warmup": int(n_warmup),
            "n_iters": int(n_iters),
            "device_median_us": d_med,
            "device_p99_us": d_p99,
            "device_iqr_us": d_iqr,
            "wall_median_us": w_med,
            "wall_p99_us": w_p99,
            "wall_iqr_us": w_iqr,
            "host_transfer_median_us": xfer_us,
            "host_compute_median_us": hc_us,
            "us_per_emitted_token": d_med / max(1e-9, mean_emit),
            "mean_emitted_tokens": mean_emit,
            "kernel_launches": int(launches_map[m]),
            "transient_bytes": int(transient_map[m]),
            "min_read_bytes": min_read,
            "actual_read_bytes": est_read
        })
    return rows


def run_synthetic_sensitivity_sweep(methods, vocab_sizes=(32768, 65536, 131072, 262144), noise_scales=(0.5,), batch_size=4, draft_len=4, temperature=0.7, dtype=torch.float16, n_warmup=10, n_iters=30, seed=5001, threads_per_block=256):
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    all_rows = []
    for v in vocab_sizes:
        for sigma in noise_scales:
            t = torch.randn((batch_size, draft_len + 1, v), dtype=dtype, device=device)
            d = t[:, :draft_len, :] + float(sigma) * torch.randn((batch_size, draft_len, v), dtype=dtype, device=device)
            tok = torch.randint(0, v, (batch_size, draft_len), dtype=torch.int32, device=device)
            rows = benchmark_methods(
                t, d, tok, methods=methods, temperature=temperature,
                tier="T-B-synth", workload=f"synthetic_v{v}_s{sigma}", split="synthetic",
                n_warmup=n_warmup, n_iters=n_iters, seed=seed, threads_per_block=threads_per_block
            )
            all_rows.extend(rows)
    return all_rows
