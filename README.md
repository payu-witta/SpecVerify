# SpecVerify: Fused Parallel GPU Verification for Speculative Decoding

> **Research Objective:** Investigate whether fused parallel GPU verification reduces speculative decoding overhead while strictly preserving the exact target sampling distribution.

## Abstract
Speculative decoding accelerates Large Language Model (LLM) inference, but the verification step often becomes a memory and compute bottleneck. In this project, I designed and implemented a suite of fused C++20/CUDA verification kernels that process draft tokens in parallel without materializing massive `[B, K, V]` probability tensors. 

Evaluated across SmolLM2 and Qwen2.5 on RTX 4060 (`sm_89`) and Tesla T4 (`sm_75`) GPUs, the proposed approach preserves the exact target sampling distribution while **cutting median verification latency by over 87%** against exact PyTorch baselines (and >83% against FlashInfer). I also provide a rigorous statistical analysis demonstrating that while verification is highly optimized, practical end-to-end speedups in single-request eager Python decoding remain limited by sequential draft calls, highlighting that fused verification primarily benefits batched or compiled serving engines.

## Key Contributions
- **Memory-Efficient Fused Kernels:** Eliminated the need to materialize probability tensors (saving up to `700.1 MB` at `B=64, K=8, V=151,936`) by fusing Log-Sum-Exp, acceptance logic, and categorical sampling into custom CUDA kernels.
- **Exact Distribution Preservation:** Achieved `99.999935%` exact parity with an independent `float64` NumPy oracle, with zero disagreements across real-logit workload checks and margins `< 0.52` fp32 ULP.
- **Rigorous Statistical Validation:** Implemented Holm-Bonferroni corrected chi-square/G-tests with 7 planted-bug controls to mathematically guarantee distribution preservation (0/219 rejections at $\alpha=0.01$).
- **Production-Grade Systems Engineering:** Built a libtorch-free, zero-copy C++20/CUDA core with comprehensive testing (17 C++ GoogleTests, 16 Python pytests) and one-command reproducibility.

## Methodology & System Design

Given draft tokens and target/draft logits ($p$ and $q$), the kernels accept matching tokens in parallel, locate the first rejection using a warp ballot prefix-AND, and sample the replacement token from $\text{norm}(\max(0, p - q))$ (or bonus $p$ when all $K$ draft tokens pass or residual mass is zero).

### Core CUDA Primitives
- **Philox4x32-10 RNG:** Custom implementation (`philox.cuh`) for reproducible, high-throughput random number generation.
- **Warp-Shuffle Online Log-Sum-Exp:** Avoids shared memory bank conflicts and global memory round-trips during probability normalization.
- **Coalesced 128-bit Tile-Scan Inverse CDF:** Enables highly efficient categorical sampling directly from logits (`cuda_primitives.cuh`).

### Kernel Variants
| Variant | Decomposition | Use Case |
|---|---|---|
| **`FusedTwoLaunchBlockPerPos`** *(Default)* | 2 launches: Block per `(row, pos)` for LSE/acceptance, Block per row for ballot/scan. | Optimal general-purpose performance. |
| **`FusedOneLaunchBlockPerPos`** | 1 launch with atomic cross-block completion counter. | Slightly faster at small `B * K` on WSL2. |
| **`Fused[One/Two]LaunchBlockPerRow`** | Block per batch row with `O(B)` workspace. | Large batch sizes where `B` alone fills the GPU. |
| **Ablations** | `UnfusedGpu`, `FusedSharedMemReduce`, `FusedGumbelMax`, `HostSequentialCpp` | Isolating memory materialization, tree reduction, and host overhead. |

## Experimental Results

Evaluated on a frozen configuration (`FusedTwoLaunchBlockPerPos`, `threads=1024`) across 480 `(workload, B, K, T)` confirmation cells on a local RTX 4060 Laptop and a clean-room Colab Tesla T4.

### 1. Statistical Rigor & Distribution Preservation
- **0 / 219** Holm-Bonferroni rejections (`N=100,000`, $\alpha=0.01$, 99%-power detectable TVD `0.0083` to `0.0174`) and **7 / 7** planted bugs rejected (`adj_p=0.0`) on both GPUs.
- **99.999935%** exact parity (`9 / 13,802,560` differences, every margin `1.29e-8` to `6.17e-8`, `< 0.52` fp32 ULP) against the independent `float64` NumPy oracle.
- *Edge Diagnostics:* One synthetic draw fell `+3.02 sigma` outside its unadjusted 99% CI identically in both the `float64` oracle and CUDA kernel (`adj_p=1.0`). `Qwen2.5` W2 hit an exact fp16 top-2 logit tie where SpecVerify matched PyTorch `b2_hf` bit-for-bit.

### 2. Operator Latency & End-to-End Impact

| Metric (`FusedTwoLaunchBlockPerPos`, `tpb=1024`) | RTX 4060 (`sm_89`) | Colab T4 (`sm_75`) |
|---|---:|---:|
| Cells $\ge 25\%$ faster vs fastest exact PyTorch baseline | **455 / 480 (94.8%)** | **450 / 480 (93.8%)** |
| Median latency reduction vs fastest exact baseline | **87.7%** | **87.3%** |
| Stochastic cells (`T in {0.7, 1.0}`) $\ge 25\%$ faster | 320 / 320 (100%) | 320 / 320 (100%) |
| Median reduction vs FlashInfer 0.2.2.post1 (full from logits) | **83.3%** | **83.6%** |
| `B=64, K=4, V=151,936, T=0.7` (vs `b2_vllm_exact`) | 0.80 ms (vs 10.76 ms) | 0.82 ms (vs 12.28 ms) |
| `B=1, K=4, T=0.7` eager Python verify share of decode step | 0.07% to 0.14% | 0.10% to 0.19% |

**Key Takeaways:**
- **Batched Dominance:** Every cell under 25% reduction occurs at greedy `T=0.0` with `B in {16, 64}`, where PyTorch's bare `argmax` already saturates memory bandwidth. Against FlashInfer's bare kernel, SpecVerify wins on `272/320` cells (RTX 4060) unless probabilities are already materialized.
- **System Bottleneck Awareness:** In single-request (`B=1`) eager Hugging Face Python decoding, four sequential draft calls take `110` to `133 ms`. Verification is under `0.2%` of step time, proving that fused verification matters primarily in batched (`B=16` to `64`) or compiled serving engines (e.g., vLLM) rather than `B=1` eager Python.

## Reproducibility & Project Architecture

The project is engineered for strict reproducibility. Trace bundles and caches stay out of Git. `capture_traces.py` and `run_evaluation.py` keep the `dev` and `confirm` prompt slices disjoint and require `--unlock-confirm` before touching the confirmation split.

### Architecture Overview
- **`src/` (C++20/CUDA Core):** LibTorch-free implementation containing the fused kernels, unfused baselines, and host sequential fallbacks.
- **`python/` (Bindings & Statistical Oracle):** Zero-copy `pybind11` wrapper, independent `float64` NumPy oracle, Holm-Bonferroni statistical tests, PyTorch/FlashInfer baselines, and Spec-Bench trace capture.
- **`tests/` (Rigorous Validation):** 17 C++ GoogleTests (edge cases, properties, pilot), CUDA stream parity tests, and 16 Python `pytest` tests.
- **`bench/` & `scripts/` (Evaluation):** Standalone C++ benchmark reporting CUDA-event device time, wall time, and workspace bytes. Includes staged evaluation runners and one-command reproduction.

### Extensibility
To add a new kernel variant: add an enum value in `include/specverify/types.hpp`, implement it in `src/verify_fused.cu`, wire it into `src/verify_dispatch.cu` and `python/bindings.cpp`. The existing oracle parity and property tests will automatically exercise the new variant.

## Setup & Execution

**Requirements:** Linux or WSL2 with an NVIDIA GPU (`sm_75` or `sm_89`), Python 3.12, GCC 13, CMake 3.28+, and CUDA 12.4. 

The setup script installs a local CUDA 12.4.1 toolchain and Python venv without `sudo`:

```bash
# 1. Environment Setup
SV_CACHE_ROOT=/path/to/cache bash scripts/setup_wsl_env.sh
source "$HOME/specverify-env/activate.sh"

# 2. Build (Use -j2 on WSL2 to avoid nvcc memory pressure)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89" \
  -DSPECVERIFY_BUILD_TESTS=ON -DSPECVERIFY_BUILD_BENCH=ON -DSPECVERIFY_BUILD_PYTHON=ON
cmake --build build -j2