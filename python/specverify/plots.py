from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_operator_latency(rows, out_path, title="Operator Verification Latency"):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    methods = sorted({r["method"] for r in rows})
    batches = sorted({r["batch_size"] for r in rows})

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(batches))
    width = 0.82 / max(1, len(methods))

    for i, m in enumerate(methods):
        meds = []
        iqrs = []
        for b in batches:
            sub = [r for r in rows if r["method"] == m and r["batch_size"] == b]
            meds.append(float(np.median([r["device_median_us"] for r in sub])) if sub else 0.0)
            iqrs.append(float(np.median([r["device_iqr_us"] for r in sub])) if sub else 0.0)
        ax.bar(x + (i - 0.5 * (len(methods) - 1)) * width, meds, width=width, yerr=iqrs, capsize=2, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in batches])
    ax.set_ylabel("Device median latency (us)")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.legend(fontsize=7.5, bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cost_anatomy(rows, out_path, title="Cost Anatomy"):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    methods = [r["method"] for r in rows]
    dev_us = [r["device_median_us"] for r in rows]
    wall_us = [r["wall_median_us"] for r in rows]
    launches = [r["kernel_launches"] for r in rows]
    trans_mb = [r["transient_bytes"] / (1024.0 * 1024.0) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(len(methods))

    axes[0].bar(x - 0.2, dev_us, width=0.4, label="Device")
    axes[0].bar(x + 0.2, wall_us, width=0.4, label="Wall")
    axes[0].set_yscale("log")
    axes[0].set_title("Device vs Wall (us)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=38, ha="right", fontsize=7.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, launches)
    axes[1].set_title("CUDA Kernel Launches")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=38, ha="right", fontsize=7.5)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, trans_mb)
    axes[2].set_title("Transient Memory (MB)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods, rotation=38, ha="right", fontsize=7.5)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distribution_validation(dist_rows, planted_bug_rows, out_path, title="Distribution Validation"):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    labels = [r["label"] for r in dist_rows]
    tvds = [r["tvd_est"] for r in dist_rows]
    err_low = [max(0.0, r["tvd_est"] - r["tvd_ci_low"]) for r in dist_rows]
    err_high = [max(0.0, r["tvd_ci_high"] - r["tvd_est"]) for r in dist_rows]
    noise = [r["tvd_noise_baseline"] for r in dist_rows]

    x = np.arange(len(labels))
    axes[0].errorbar(x, tvds, yerr=[err_low, err_high], fmt="o", capsize=4, label="Empirical TVD (99% CI)")
    axes[0].plot(x, noise, "s--", label="Multinomial noise baseline")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("Total Variation Distance")
    axes[0].set_title("TVD vs Sampling Noise Baseline")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    bug_names = [r["label"] for r in planted_bug_rows]
    neg_log_p = [-np.log10(max(1e-300, r["p_value_adjusted"])) for r in planted_bug_rows]
    xb = np.arange(len(bug_names))
    axes[1].bar(xb, neg_log_p)
    axes[1].axhline(-np.log10(0.01), color="red", linestyle="--", label="alpha=0.01 threshold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(bug_names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("-log10(Holm-adjusted p)")
    axes[1].set_title("Planted-Bug Positive Controls")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_e2e_share(e2e_rows, out_path, title="T-C End-to-End Step Breakdown (Mean Across W1-W5)"):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    order = []
    for r in e2e_rows:
        key = (r.get("pair"), r["method"])
        if key not in grouped:
            order.append(key)
        grouped[key].append(r)

    labels = [f"{p}:{m}" if p else m for p, m in order]
    draft_ms = np.array([float(np.mean([r.get("mean_draft_ms", 0.0) for r in grouped[k]])) for k in order])
    target_ms = np.array([float(np.mean([r.get("mean_target_ms", 0.0) for r in grouped[k]])) for k in order])
    verify_ms = np.array([float(np.mean([r.get("mean_verify_ms", 0.0) for r in grouped[k]])) for k in order])
    step_ms = np.array([float(np.mean([r.get("mean_step_ms", 0.0) for r in grouped[k]])) for k in order])
    # target_only stores step time in mean_step_ms only
    target_only_mask = (draft_ms == 0.0) & (target_ms == 0.0) & (step_ms > 0.0)
    target_ms = np.where(target_only_mask, step_ms, target_ms)
    tps = [float(np.mean([r["tokens_per_sec"] for r in grouped[k]])) for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(labels))
    axes[0].bar(x, draft_ms, label="Draft")
    axes[0].bar(x, target_ms, bottom=draft_ms, label="Target")
    axes[0].bar(x, verify_ms, bottom=draft_ms + target_ms, label="Verify")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean step time (ms)")
    axes[0].set_title("Decode Step Breakdown")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, tps)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("Tokens / sec")
    axes[1].set_title("End-to-End Throughput")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
