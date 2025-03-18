import json
from pathlib import Path

TRACE_META_FIELDS = (
    "schema_version",
    "workload",
    "split",
    "model_pair",
    "draft_model_id",
    "draft_revision",
    "target_model_id",
    "target_revision",
    "dataset_id",
    "dataset_revision",
    "vocab_size",
    "draft_len",
    "num_contexts",
    "dtype",
    "temperature",
    "seed",
    "actual_utc",
    "git_commit"
)

PROVENANCE_FIELDS = (
    "schema_version",
    "protocol_version",
    "protocol_sha256",
    "actual_utc",
    "git_commit",
    "gpu_name",
    "compute_cap",
    "driver_version",
    "cuda_version",
    "torch_version",
    "platform",
    "split",
    "seed"
)

RESULT_DIST_FIELDS = (
    "tier",
    "workload",
    "split",
    "method",
    "dtype",
    "vocab_size",
    "draft_len",
    "batch_size",
    "temperature",
    "n_trials",
    "test_family",
    "stat_value",
    "dof",
    "p_value",
    "p_value_adjusted",
    "alpha",
    "passed",
    "tvd_est",
    "tvd_ci_low",
    "tvd_ci_high",
    "tvd_noise_baseline",
    "detectable_tvd",
    "accept_rate_measured",
    "accept_rate_closed_form",
    "accept_ci_low",
    "accept_ci_high",
    "oracle_agreement_rate",
    "oracle_disagreements",
    "greedy_exact_match"
)

RESULT_LATENCY_FIELDS = (
    "tier",
    "workload",
    "split",
    "method",
    "dtype",
    "vocab_size",
    "draft_len",
    "batch_size",
    "temperature",
    "n_warmup",
    "n_iters",
    "device_median_us",
    "device_p99_us",
    "device_iqr_us",
    "wall_median_us",
    "wall_p99_us",
    "wall_iqr_us",
    "host_transfer_median_us",
    "us_per_emitted_token",
    "mean_emitted_tokens",
    "kernel_launches",
    "transient_bytes",
    "min_read_bytes",
    "actual_read_bytes"
)


def _check_required(obj, fields, label):
    missing = [k for k in fields if k not in obj]
    if missing:
        raise ValueError(f"{label} missing required fields: {missing}")


def validate_trace_meta(meta):
    _check_required(meta, TRACE_META_FIELDS, "trace_meta")
    if meta["split"] not in ("dev", "confirm", "control", "synthetic"):
        raise ValueError(f"invalid split: {meta['split']}")
    if meta["dtype"] not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"invalid dtype: {meta['dtype']}")


def validate_provenance(prov):
    _check_required(prov, PROVENANCE_FIELDS, "provenance")


def save_trace_bundle(out_dir, meta, target_logits, draft_logits, draft_tokens):
    import numpy as np
    validate_trace_meta(meta)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    n = int(meta["num_contexts"])
    k = int(meta["draft_len"])
    v = int(meta["vocab_size"])
    if target_logits.shape != (n, k + 1, v):
        raise ValueError(f"target_logits shape {target_logits.shape} != {(n, k + 1, v)}")
    if draft_logits.shape != (n, k, v):
        raise ValueError(f"draft_logits shape {draft_logits.shape} != {(n, k, v)}")
    if draft_tokens.shape != (n, k):
        raise ValueError(f"draft_tokens shape {draft_tokens.shape} != {(n, k)}")
    np.save(d / "target_logits.npy", target_logits)
    np.save(d / "draft_logits.npy", draft_logits)
    np.save(d / "draft_tokens.npy", draft_tokens.astype(np.int32, copy=False))
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_trace_bundle(trace_dir, mmap_mode="r"):
    import numpy as np
    d = Path(trace_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    validate_trace_meta(meta)
    target = np.load(d / "target_logits.npy", mmap_mode=mmap_mode)
    draft = np.load(d / "draft_logits.npy", mmap_mode=mmap_mode)
    tokens = np.load(d / "draft_tokens.npy", mmap_mode=mmap_mode)
    return meta, target, draft, tokens
