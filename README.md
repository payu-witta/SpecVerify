# SpecVerify

Investigated whether fused parallel GPU verification reduces speculative decoding overhead while preserving the target sampling distribution.

Across SmolLM2 and Qwen2.5 traces on RTX 4060 and Tesla T4, fused C++20/CUDA verification kernels preserve exact target sampling and cut median verification latency by over 87% against exact PyTorch baselines (and over 83% against FlashInfer from logits). In single-request eager Python decoding, verification is still under 0.2% of step time because sequential draft calls dominate, so the practical speedup applies primarily to batched or compiled serving engines.

Given draft tokens and target/draft logits (`p` and `q`), the kernels accept matching tokens in parallel, locate the first rejection with a warp ballot prefix-AND, and sample the replacement token from `norm(max(0, p - q))` (or bonus `p` when all `K` draft tokens pass or residual mass is zero) without materializing `[B, K, V]` probability tensors.

## Layout

include/specverify/ and src/
- libtorch-free C++20/CUDA library: Philox4x32-10 RNG (`philox.cuh`), warp-shuffle online Log-Sum-Exp and coalesced 128-bit tile-scan inverse CDF (`cuda_primitives.cuh`), fused kernels (`verify_fused.cu`), unfused GPU baseline (`verify_unfused.cu`), host sequential baseline (`host_sequential.cpp`), and categorical sampling (`sample_categorical.cu`)

python/
- zero-copy pybind11 wrapper (`bindings.cpp`), independent float64 NumPy oracle (`oracle.py`), Holm-Bonferroni chi-square/G-tests and 7 planted-bug controls (`stats.py`), PyTorch B1/B2 baselines (`baselines.py`), FlashInfer 0.2.2.post1 wrapper (`flashinfer_check.py`), Spec-Bench trace capture (`traces.py`), benchmark harness (`bench_harness.py`), KV-cached decode loop (`e2e.py`), and plotting (`plots.py`)

bench/
- standalone libtorch-free C++ benchmark (`bench_specverify.cpp`) reporting CUDA-event device time, wall time, workspace bytes, and launch counts

tests/
- 17 C++ GoogleTests (`test_philox.cpp`, `test_edge_cases.cpp`, `test_properties.cpp`, `test_pilot.cpp`), CUDA stream parity test (`test_pilot_py.py`), and 16 Python pytest tests (`tests/python/`)

scripts/ and env/
- pinned dependency list (`env/requirements-pinned.txt`), WSL/Linux toolchain setup (`setup_wsl_env.sh`), trace capture (`capture_traces.py`), staged evaluation runner (`run_evaluation.py`), and one-command reproduction (`reproduce.sh`)

To add a kernel variant, add an enum value in `include/specverify/types.hpp`, implement it in `src/verify_fused.cu`, wire it into `src/verify_dispatch.cu` and `python/bindings.cpp`, and the existing oracle parity and property tests will exercise it.

## Setup

Linux or WSL2 with an NVIDIA GPU (`sm_75` or `sm_89`), Python 3.12, GCC 13, CMake 3.28+, and CUDA 12.4. The setup script installs a local CUDA 12.4.1 toolchain and Python venv without `sudo`:

```
SV_CACHE_ROOT=/path/to/cache bash scripts/setup_wsl_env.sh
source "$HOME/specverify-env/activate.sh"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89" \
  -DSPECVERIFY_BUILD_TESTS=ON -DSPECVERIFY_BUILD_BENCH=ON -DSPECVERIFY_BUILD_PYTHON=ON
cmake --build build -j2
```

Set `SPECVERIFY_CACHE_DIR` (or `HF_HOME`) to a drive with space for model weights and fp16 logit traces. Use `-j2` on WSL2 to avoid `nvcc` memory pressure.

## Run

| step | command |
|---|---|
| C++ unit tests | `./build/specverify_tests` |
| CUDA stream check | `PYTHONPATH=build:python python tests/test_pilot_py.py` |
| Python test suite | `PYTHONPATH=build:python pytest -v tests/python` |
| C++ benchmark | `./build/bench_specverify --B 4 --K 4 --V 151936 --dtype f16 --threads 1024` |
| capture traces | `python scripts/capture_traces.py --pair qwen25 --split dev --out-root cache/traces` |
| smoke eval | `PYTHONPATH=build:python python scripts/run_evaluation.py --split dev --smoke --out-dir results/smoke` |
| full reproduce | `SPECVERIFY_CACHE_DIR=cache OUT_DIR=results bash scripts/reproduce.sh` |

Trace bundles and caches stay out of Git. `capture_traces.py` and `run_evaluation.py` keep the `dev` and `confirm` prompt slices disjoint and require `--unlock-confirm` before touching the confirmation split.

## Models and data

| what | source | terms |
|---|---|---|
| Spec-Bench | `hemingkx/Spec-Bench` (`6d56ad24`) | Apache-2.0 |
| SmolLM2 pair (`V=49,152`) | `HuggingFaceTB/SmolLM2-135M-Instruct` and `1.7B-Instruct` | Apache-2.0 |
| Qwen2.5 pair (`V=151,936`) | `Qwen/Qwen2.5-0.5B-Instruct` and `1.5B-Instruct` | Apache-2.0 |

Exact commit revisions and the `question.jsonl` SHA-256 hash are pinned in `python/specverify/traces.py`. Workloads W1 through W5 cover MT-Bench (`0..4` dev, `5..9` confirm per subcategory), summarization, translation, QA, and math reasoning (`0..39` dev, `40..79` confirm).

## Kernels

`FusedTwoLaunchBlockPerPos` (default, 1024 threads/block)
- launch 1 assigns one block per `(row, pos)` for fused `p`/`q` online LSE and acceptance decisions (`1` byte per `(row, pos)` workspace, `160 B` at `B=4, K=4`), and launch 2 assigns one block per row for ballot prefix-AND and coalesced two-pass tile-scan inverse CDF

`FusedOneLaunchBlockPerPos`
- same block-per-position decomposition with an atomic cross-block completion counter, slightly faster at small `B * K` on WSL2 but slower than two-launch at `B=64, K=8` on T4 due to barrier stalls

`FusedOneLaunchBlockPerRow` and `FusedTwoLaunchBlockPerRow`
- one block per batch row with `0 B` or `O(B)` workspace, useful at large batch sizes when `B` alone fills the GPU

`UnfusedGpu`, `FusedSharedMemReduce`, `FusedGumbelMax`, and `HostSequentialCpp`
- ablations isolating probability materialization (`24.3 MB` at `B=4, K=4, V=151,936` and `700.1 MB` at `B=64, K=8`), shared-memory tree reduction, Gumbel-max sampling, and host sequential execution

## Findings

Evaluated on a frozen configuration (`FusedTwoLaunchBlockPerPos`, `threads=1024`) across 480 `(workload, B, K, T)` confirmation cells (`B in {1,4,16,64}`, `K in {1,2,4,8}`, `T in {0.0,0.7,1.0}`, float16 logits) on a local RTX 4060 Laptop (`sm_89`) and a clean-room Colab Tesla T4 (`sm_75`):

Distribution preservation
- `0 / 219` Holm-Bonferroni rejections (`N=100,000`, `alpha=0.01`, 99%-power detectable TVD `0.0083` to `0.0174`) and `7 / 7` planted bugs rejected (`adj_p=0.0`) on both GPUs
- `99.999935%` exact parity (`9 / 13,802,560` differences, every margin `1.29e-8` to `6.17e-8`, `< 0.52` fp32 ULP) against the independent float64 NumPy oracle, with `0` disagreements across all 10 real-logit workload checks
- two edge diagnostics noted in confirmation: one synthetic draw (`ta_seed9002`, `V=32, K=8, T=0.7`) fell `+3.02 sigma` outside its unadjusted 99% acceptance CI identically in both the float64 oracle and CUDA kernel (`0` disagreements, `adj_p=1.0`), and `Qwen2.5` W2 (`max_length=256`, fp16) hit an exact fp16 top-2 logit tie (`21.578125`) between single-token and batched forwards where SpecVerify matched PyTorch `b2_hf` bit-for-bit across all 32 tokens

Operator latency and end-to-end context

| metric (`FusedTwoLaunchBlockPerPos`, `tpb=1024`) | RTX 4060 (`sm_89`) | Colab T4 (`sm_75`) |
|---|---:|---:|
| cells `>= 25%` faster vs fastest exact PyTorch baseline | 455 / 480 (94.8%) | 450 / 480 (93.8%) |
| median latency reduction vs fastest exact baseline | 87.7% | 87.3% |
| stochastic cells (`T in {0.7, 1.0}`) `>= 25%` faster | 320 / 320 (100%) | 320 / 320 (100%) |
| median reduction vs FlashInfer 0.2.2.post1 (full from logits) | 83.3% (320 / 320) | 83.6% (320 / 320) |
| `B=64, K=4, V=151,936, T=0.7` (vs `b2_vllm_exact`) | 0.80 ms (vs 10.76 ms) | 0.82 ms (vs 12.28 ms) |
| `B=1, K=4, T=0.7` eager Python verify share of decode step | 0.07% to 0.14% | 0.10% to 0.19% |

Every cell under 25% reduction occurs at greedy `T=0.0` with `B in {16, 64}`, where PyTorch's bare `argmax` already saturates memory bandwidth (SpecVerify remains `+1.5%` to `+22.6%` faster). Against FlashInfer's bare kernel excluding softmax prep (`flashinfer_kernel_only`), SpecVerify is faster on `272 / 320` cells on RTX 4060 and `259 / 320` on T4, while FlashInfer wins at `B=64, V=151,936` when probabilities are already materialized in memory. In single-request (`B=1`) eager Hugging Face Python decoding, four sequential draft calls take `110` to `133 ms`, so speculative `tokens/sec` (`13.9` to `25.3`) trails target-only (`29.4` to `41.2`) and verification is under `0.2%` of step time. Fused verification therefore matters primarily in batched (`B=16` to `64`) or compiled serving engines rather than `B=1` eager Python.
