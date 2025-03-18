import pytest
import torch

from specverify.bench_harness import (
    benchmark_methods,
    collect_provenance,
    run_synthetic_sensitivity_sweep
)
from specverify.plots import (
    plot_cost_anatomy,
    plot_distribution_validation,
    plot_e2e_share,
    plot_operator_latency
)
from specverify.schema import RESULT_LATENCY_FIELDS, validate_provenance

try:
    import _specverify as sv
except ImportError:
    sv = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_benchmark_methods_and_provenance(tmp_path):
    device = torch.device("cuda:0")
    b, k, v = 2, 2, 64
    t = torch.randn((b, k + 1, v), dtype=torch.float16, device=device)
    d = torch.randn((b, k, v), dtype=torch.float16, device=device)
    tok = torch.randint(0, v, (b, k), dtype=torch.int32, device=device)

    methods = ["b1_torch_seq", "b2_hf", "b2_vllm_exact", "b2_vllm_tiny", "flashinfer_full", "flashinfer_kernel_only"]
    if sv is not None:
        methods.extend(["specverify:FusedTwoLaunchBlockPerRow", "b1_cpp_seq"])
    rows = benchmark_methods(t, d, tok, methods=methods, temperature=0.7, n_warmup=2, n_iters=5, threads_per_block=256)
    assert len(rows) == len(methods)
    for r in rows:
        for field in RESULT_LATENCY_FIELDS:
            assert field in r, f"missing field {field}"
        assert r["device_median_us"] > 0.0
        if r["method"] != "b1_cpp_seq":
            assert r["kernel_launches"] >= 1
        else:
            assert r["host_compute_median_us"] > 0.0

    prov = collect_provenance("v1", "deadbeef", "dev", 4201)
    validate_provenance(prov)

    synth_rows = run_synthetic_sensitivity_sweep(["b2_hf"], vocab_sizes=(128, 256), batch_size=2, draft_len=2, n_warmup=1, n_iters=3)
    assert len(synth_rows) == 2
    assert all(r["split"] == "synthetic" for r in synth_rows)

    plot_operator_latency(rows, tmp_path / "op_lat.png")
    plot_cost_anatomy(rows, tmp_path / "cost.png")
    plot_distribution_validation(
        [{"label": "b2_hf", "tvd_est": 0.002, "tvd_ci_low": 0.001, "tvd_ci_high": 0.003, "tvd_noise_baseline": 0.002}],
        [{"label": "bug1", "p_value_adjusted": 1e-20}],
        tmp_path / "dist.png"
    )
    plot_e2e_share(
        [{"method": "b2_hf", "mean_draft_ms": 2.0, "mean_target_ms": 5.0, "mean_verify_ms": 0.3, "tokens_per_sec": 120.0}],
        tmp_path / "e2e.png"
    )
    assert (tmp_path / "op_lat.png").exists()
    assert (tmp_path / "cost.png").exists()
    assert (tmp_path / "dist.png").exists()
    assert (tmp_path / "e2e.png").exists()
