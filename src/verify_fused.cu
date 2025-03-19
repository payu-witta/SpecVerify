#include "specverify/specverify.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "cuda_primitives.cuh"
#include "philox.cuh"

namespace specverify {

namespace {

template <typename T>
__device__ __forceinline__ void eval_position_accept(
    const T* p_row,
    const T* q_row,
    int32_t vocab_size,
    int32_t x,
    float inv_temp,
    const RngConfig& rng,
    uint64_t global_row,
    int32_t pos,
    const float* ext_accept_u,
    float* smem_m,
    float* smem_d,
    bool* out_ok,
    float* out_ap,
    float* out_lse_p,
    float* out_lse_q) {
    float lse_p = 0.0f;
    float lse_q = 0.0f;
    block_online_lse_pair<T>(p_row, q_row, vocab_size, inv_temp, smem_m, smem_d, &lse_p, &lse_q);
    if (out_lse_p) {
        *out_lse_p = lse_p;
    }
    if (out_lse_q) {
        *out_lse_q = lse_q;
    }
    if (threadIdx.x == 0) {
        bool ok = false;
        float ap = 0.0f;
        if (x >= 0 && x < vocab_size) {
            float lp = to_float(p_row[x]);
            float lq = to_float(q_row[x]);
            if (is_neg_inf(lp)) {
                ok = false;
                ap = 0.0f;
            } else if (is_neg_inf(lq)) {
                ok = true;
                ap = 1.0f;
            } else {
                float log_ratio = (lp * inv_temp - lse_p) - (lq * inv_temp - lse_q);
                ap = (log_ratio >= 0.0f) ? 1.0f : expf(log_ratio);
                float u = ext_accept_u
                    ? ext_accept_u[pos]
                    : philox_uniform24(rng, global_row, pos, RngPurpose::AcceptUniform);
                ok = (log_ratio >= 0.0f || u == 0.0f) ? true : (logf(u) < log_ratio);
            }
        }
        *out_ok = ok;
        *out_ap = ap;
    }
}

__device__ __forceinline__ int32_t warp_first_reject(uint32_t flags_mask, int32_t k) {
    uint32_t reject_mask = (~flags_mask) & ((k == 32) ? 0xFFFFFFFFu : ((1u << k) - 1u));
    return (reject_mask == 0u) ? k : (__ffs(reject_mask) - 1);
}

template <typename T>
__device__ __forceinline__ int32_t sample_stage4_inverse_cdf(
    const T* p_ctx,
    const T* q_ctx,
    int32_t n,
    int32_t k,
    int32_t vocab_size,
    float inv_temp,
    float lse_p_n,
    float lse_q_n,
    const RngConfig& rng,
    uint64_t global_row,
    const float* ext_resample_u,
    BlockPrefixScanSmem* scan_smem,
    float* out_z) {
    float u_res = ext_resample_u
        ? ext_resample_u[0]
        : philox_uniform24(rng, global_row, n, RngPurpose::ResampleUniform);
    const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
    if (n == k) {
        if (out_z && threadIdx.x == 0) {
            *out_z = 1.0f;
        }
        int32_t picked = block_sample_inverse_cdf<T, false>(
            p_n, nullptr, vocab_size, inv_temp, lse_p_n, 0.0f, u_res, scan_smem);
        return picked >= 0 ? picked : 0;
    }
    const T* q_n = q_ctx + static_cast<size_t>(n) * vocab_size;
    float z = 0.0f;
    int32_t picked = block_sample_inverse_cdf<T, true>(
        p_n, q_n, vocab_size, inv_temp, lse_p_n, lse_q_n, u_res, scan_smem, &z);
    if (out_z && threadIdx.x == 0) {
        *out_z = z;
    }
    if (picked < 0) {
        picked = block_sample_inverse_cdf<T, false>(
            p_n, nullptr, vocab_size, inv_temp, lse_p_n, 0.0f, u_res, scan_smem);
    }
    return picked >= 0 ? picked : 0;
}

template <typename T, bool UseGumbel>
__global__ void fused_one_launch_row_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    const float* external_accept_u,
    const float* external_resample_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    int32_t* accepted_counts,
    int32_t* next_tokens,
    uint8_t* raw_accept_flags,
    float* accept_probs,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            accepted_counts[b] = 0;
            next_tokens[b] = 0;
        }
        return;
    }

    __shared__ float smem_m[64];
    __shared__ float smem_d[64];
    __shared__ int32_t smem_i[32];
    __shared__ uint32_t smem_flags;
    __shared__ float smem_lse_p[32];
    __shared__ float smem_lse_q[32];
    __shared__ bool smem_ok;
    __shared__ float smem_ap;
    __shared__ BlockPrefixScanSmem scan_smem;

    if (threadIdx.x == 0) {
        smem_flags = 0u;
    }
    __syncthreads();

    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;

    if (temperature == 0.0f) {
        int32_t n = draft_len;
        int32_t greedy_tok = 0;
        for (int32_t i = 0; i < draft_len; ++i) {
            const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
            int32_t best = block_argmax_logits<T>(p_row, vocab_size, smem_m, smem_i);
            bool ok = (d_row[i] == best);
            if (threadIdx.x == 0) {
                if (raw_accept_flags) {
                    raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
                }
                if (accept_probs) {
                    accept_probs[static_cast<size_t>(b) * draft_len + i] = ok ? 1.0f : 0.0f;
                }
            }
            if (!ok && n == draft_len) {
                n = i;
                greedy_tok = best;
                if (!raw_accept_flags && !accept_probs) {
                    break;
                }
            }
        }
        if (n == draft_len) {
            const T* p_last = p_ctx + static_cast<size_t>(draft_len) * vocab_size;
            greedy_tok = block_argmax_logits<T>(p_last, vocab_size, smem_m, smem_i);
        }
        if (threadIdx.x == 0) {
            accepted_counts[b] = n;
            next_tokens[b] = greedy_tok;
            if (residual_mass) {
                residual_mass[b] = 0.0f;
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    const float* ext_a = external_accept_u ? (external_accept_u + static_cast<size_t>(b) * draft_len) : nullptr;
    for (int32_t i = 0; i < draft_len; ++i) {
        const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
        const T* q_row = q_ctx + static_cast<size_t>(i) * vocab_size;
        float lp_val = 0.0f;
        float lq_val = 0.0f;
        eval_position_accept<T>(
            p_row, q_row, vocab_size, d_row[i], inv_temp, rng, global_row, i, ext_a,
            smem_m, smem_d, &smem_ok, &smem_ap, &lp_val, &lq_val);
        if (threadIdx.x == 0) {
            smem_lse_p[i] = lp_val;
            smem_lse_q[i] = lq_val;
            if (smem_ok) {
                smem_flags |= (1u << i);
            }
            if (raw_accept_flags) {
                raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = smem_ok ? 1 : 0;
            }
            if (accept_probs) {
                accept_probs[static_cast<size_t>(b) * draft_len + i] = smem_ap;
            }
        }
        __syncthreads();
    }

    int32_t n = warp_first_reject(smem_flags, draft_len);
    if (threadIdx.x == 0) {
        accepted_counts[b] = n;
    }

    float lse_p_n = 0.0f;
    float lse_q_n = 0.0f;
    if (n == draft_len) {
        const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
        lse_p_n = block_online_lse<T>(p_n, vocab_size, inv_temp, smem_m, smem_d);
    } else {
        lse_p_n = smem_lse_p[n];
        lse_q_n = smem_lse_q[n];
    }

    if constexpr (UseGumbel) {
        const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
        int32_t picked = -1;
        if (n == draft_len) {
            picked = block_sample_gumbel_max<T, false>(
                p_n, nullptr, vocab_size, inv_temp, lse_p_n, 0.0f, rng, global_row, n, smem_m, smem_i);
            if (residual_mass && threadIdx.x == 0) {
                residual_mass[b] = 1.0f;
            }
        } else {
            const T* q_n = q_ctx + static_cast<size_t>(n) * vocab_size;
            picked = block_sample_gumbel_max<T, true>(
                p_n, q_n, vocab_size, inv_temp, lse_p_n, lse_q_n, rng, global_row, n, smem_m, smem_i);
            if (picked < 0) {
                picked = block_sample_gumbel_max<T, false>(
                    p_n, nullptr, vocab_size, inv_temp, lse_p_n, 0.0f, rng, global_row, n, smem_m, smem_i);
            }
        }
        if (threadIdx.x == 0) {
            next_tokens[b] = picked >= 0 ? picked : 0;
        }
        return;
    }

    const float* ext_r = external_resample_u ? (external_resample_u + b) : nullptr;
    float z_val = 0.0f;
    int32_t picked = sample_stage4_inverse_cdf<T>(
        p_ctx, q_ctx, n, draft_len, vocab_size, inv_temp, lse_p_n, lse_q_n,
        rng, global_row, ext_r, &scan_smem, residual_mass ? &z_val : nullptr);
    if (threadIdx.x == 0) {
        next_tokens[b] = picked;
        if (residual_mass) {
            residual_mass[b] = z_val;
        }
    }
}

template <typename T>
__global__ void fused_two_launch_row_stage1_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    const float* external_accept_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    int32_t* accepted_counts,
    float* ws_lse_p,
    float* ws_lse_q,
    uint8_t* raw_accept_flags,
    float* accept_probs) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            accepted_counts[b] = 0;
        }
        return;
    }

    __shared__ float smem_m[64];
    __shared__ float smem_d[64];
    __shared__ int32_t smem_i[32];
    __shared__ uint32_t smem_flags;
    __shared__ float smem_lse_p[32];
    __shared__ float smem_lse_q[32];
    __shared__ bool smem_ok;
    __shared__ float smem_ap;

    if (threadIdx.x == 0) {
        smem_flags = 0u;
    }
    __syncthreads();

    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;

    if (temperature == 0.0f) {
        int32_t n = draft_len;
        for (int32_t i = 0; i < draft_len; ++i) {
            const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
            int32_t best = block_argmax_logits<T>(p_row, vocab_size, smem_m, smem_i);
            bool ok = (d_row[i] == best);
            if (threadIdx.x == 0) {
                if (raw_accept_flags) {
                    raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
                }
                if (accept_probs) {
                    accept_probs[static_cast<size_t>(b) * draft_len + i] = ok ? 1.0f : 0.0f;
                }
            }
            if (!ok && n == draft_len) {
                n = i;
                if (!raw_accept_flags && !accept_probs) {
                    break;
                }
            }
        }
        if (threadIdx.x == 0) {
            accepted_counts[b] = n;
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    const float* ext_a = external_accept_u ? (external_accept_u + static_cast<size_t>(b) * draft_len) : nullptr;
    for (int32_t i = 0; i < draft_len; ++i) {
        const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
        const T* q_row = q_ctx + static_cast<size_t>(i) * vocab_size;
        float lp_val = 0.0f;
        float lq_val = 0.0f;
        eval_position_accept<T>(
            p_row, q_row, vocab_size, d_row[i], inv_temp, rng, global_row, i, ext_a,
            smem_m, smem_d, &smem_ok, &smem_ap, &lp_val, &lq_val);
        if (threadIdx.x == 0) {
            smem_lse_p[i] = lp_val;
            smem_lse_q[i] = lq_val;
            if (smem_ok) {
                smem_flags |= (1u << i);
            }
            if (raw_accept_flags) {
                raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = smem_ok ? 1 : 0;
            }
            if (accept_probs) {
                accept_probs[static_cast<size_t>(b) * draft_len + i] = smem_ap;
            }
        }
        __syncthreads();
    }

    int32_t n = warp_first_reject(smem_flags, draft_len);
    if (n == draft_len) {
        const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
        float lse_p_k = block_online_lse<T>(p_n, vocab_size, inv_temp, smem_m, smem_d);
        if (threadIdx.x == 0) {
            accepted_counts[b] = n;
            ws_lse_p[b] = lse_p_k;
            ws_lse_q[b] = 0.0f;
        }
    } else if (threadIdx.x == 0) {
        accepted_counts[b] = n;
        ws_lse_p[b] = smem_lse_p[n];
        ws_lse_q[b] = smem_lse_q[n];
    }
}

template <typename T>
__global__ void fused_two_launch_row_stage2_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* row_indices,
    const float* external_resample_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    const int32_t* accepted_counts,
    const float* ws_lse_p,
    const float* ws_lse_q,
    int32_t* next_tokens,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            next_tokens[b] = 0;
        }
        return;
    }

    __shared__ float smem_m[32];
    __shared__ int32_t smem_i[32];
    __shared__ BlockPrefixScanSmem scan_smem;

    int32_t n = accepted_counts[b];
    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;

    if (temperature == 0.0f) {
        const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
        int32_t best = block_argmax_logits<T>(p_n, vocab_size, smem_m, smem_i);
        if (threadIdx.x == 0) {
            next_tokens[b] = best;
            if (residual_mass) {
                residual_mass[b] = 0.0f;
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    const float* ext_r = external_resample_u ? (external_resample_u + b) : nullptr;
    float z_val = 0.0f;
    int32_t picked = sample_stage4_inverse_cdf<T>(
        p_ctx, q_ctx, n, draft_len, vocab_size, inv_temp, ws_lse_p[b], ws_lse_q[b],
        rng, global_row, ext_r, &scan_smem, residual_mass ? &z_val : nullptr);
    if (threadIdx.x == 0) {
        next_tokens[b] = picked;
        if (residual_mass) {
            residual_mass[b] = z_val;
        }
    }
}

template <typename T>
__global__ void fused_pos_stage1_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    const float* external_accept_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    float* ws_lse_p,
    float* ws_lse_q,
    uint8_t* ws_flags,
    uint8_t* raw_accept_flags,
    float* accept_probs) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    int32_t pos = static_cast<int32_t>(blockIdx.y);
    if (b >= batch_size || pos > draft_len) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        return;
    }

    __shared__ float smem_m[64];
    __shared__ float smem_d[64];
    __shared__ int32_t smem_i[32];
    __shared__ bool smem_ok;
    __shared__ float smem_ap;

    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_row = target_logits + (static_cast<size_t>(ctx) * p_stride_ctx + static_cast<size_t>(pos) * vocab_size);

    if (temperature == 0.0f) {
        if (pos == draft_len) {
            return;
        }
        int32_t best = block_argmax_logits<T>(p_row, vocab_size, smem_m, smem_i);
        if (threadIdx.x == 0) {
            int32_t x = draft_tokens[static_cast<size_t>(b) * draft_len + pos];
            uint8_t ok = (x == best) ? 1 : 0;
            size_t idx = static_cast<size_t>(b) * draft_len + pos;
            ws_flags[idx] = ok;
            if (raw_accept_flags) {
                raw_accept_flags[idx] = ok;
            }
            if (accept_probs) {
                accept_probs[idx] = ok ? 1.0f : 0.0f;
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    if (pos == draft_len) {
        float lse_p = block_online_lse<T>(p_row, vocab_size, inv_temp, smem_m, smem_d);
        if (threadIdx.x == 0) {
            ws_lse_p[static_cast<size_t>(b) * (draft_len + 1) + pos] = lse_p;
        }
        return;
    }

    const T* q_row = draft_logits + (static_cast<size_t>(ctx) * q_stride_ctx + static_cast<size_t>(pos) * vocab_size);
    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    int32_t x = draft_tokens[static_cast<size_t>(b) * draft_len + pos];
    const float* ext_a = external_accept_u ? (external_accept_u + static_cast<size_t>(b) * draft_len) : nullptr;
    float lp_val = 0.0f;
    float lq_val = 0.0f;
    eval_position_accept<T>(
        p_row, q_row, vocab_size, x, inv_temp, rng, global_row, pos, ext_a,
        smem_m, smem_d, &smem_ok, &smem_ap, &lp_val, &lq_val);
    if (threadIdx.x == 0) {
        ws_lse_p[static_cast<size_t>(b) * (draft_len + 1) + pos] = lp_val;
        size_t q_idx = static_cast<size_t>(b) * draft_len + pos;
        ws_lse_q[q_idx] = lq_val;
        ws_flags[q_idx] = smem_ok ? 1 : 0;
        if (raw_accept_flags) {
            raw_accept_flags[q_idx] = smem_ok ? 1 : 0;
        }
        if (accept_probs) {
            accept_probs[q_idx] = smem_ap;
        }
    }
}

template <typename T>
__global__ void fused_pos_stage2_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* row_indices,
    const float* external_resample_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    const float* ws_lse_p,
    const float* ws_lse_q,
    const uint8_t* ws_flags,
    int32_t* accepted_counts,
    int32_t* next_tokens,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            accepted_counts[b] = 0;
            next_tokens[b] = 0;
        }
        return;
    }

    __shared__ float smem_m[32];
    __shared__ int32_t smem_i[32];
    __shared__ BlockPrefixScanSmem scan_smem;

    int32_t lane = threadIdx.x & 31;
    uint32_t mask = 0u;
    if (threadIdx.x < 32) {
        uint8_t flag = (lane < draft_len) ? ws_flags[static_cast<size_t>(b) * draft_len + lane] : 1;
        mask = __ballot_sync(0xFFFFFFFFu, flag != 0);
    }
    __shared__ int32_t smem_n;
    if (threadIdx.x == 0) {
        smem_n = warp_first_reject(mask, draft_len);
        accepted_counts[b] = smem_n;
    }
    __syncthreads();
    int32_t n = smem_n;

    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;

    if (temperature == 0.0f) {
        const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
        int32_t best = block_argmax_logits<T>(p_n, vocab_size, smem_m, smem_i);
        if (threadIdx.x == 0) {
            next_tokens[b] = best;
            if (residual_mass) {
                residual_mass[b] = 0.0f;
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    const float* ext_r = external_resample_u ? (external_resample_u + b) : nullptr;
    float lse_p_n = ws_lse_p[static_cast<size_t>(b) * (draft_len + 1) + n];
    float lse_q_n = (n < draft_len) ? ws_lse_q[static_cast<size_t>(b) * draft_len + n] : 0.0f;
    float z_val = 0.0f;
    int32_t picked = sample_stage4_inverse_cdf<T>(
        p_ctx, q_ctx, n, draft_len, vocab_size, inv_temp, lse_p_n, lse_q_n,
        rng, global_row, ext_r, &scan_smem, residual_mass ? &z_val : nullptr);
    if (threadIdx.x == 0) {
        next_tokens[b] = picked;
        if (residual_mass) {
            residual_mass[b] = z_val;
        }
    }
}

template <typename T>
__global__ void fused_one_launch_pos_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    const float* external_accept_u,
    const float* external_resample_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    int32_t* ws_cand_tokens,
    uint8_t* ws_flags,
    float* ws_z,
    uint8_t* raw_accept_flags,
    float* accept_probs) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    int32_t pos = static_cast<int32_t>(blockIdx.y);
    if (b >= batch_size || pos > draft_len) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        return;
    }

    __shared__ float smem_m[64];
    __shared__ float smem_d[64];
    __shared__ int32_t smem_i[32];
    __shared__ bool smem_ok;
    __shared__ float smem_ap;
    __shared__ BlockPrefixScanSmem scan_smem;

    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;
    const T* p_row = p_ctx + static_cast<size_t>(pos) * vocab_size;

    if (temperature == 0.0f) {
        int32_t best = block_argmax_logits<T>(p_row, vocab_size, smem_m, smem_i);
        if (threadIdx.x == 0) {
            ws_cand_tokens[static_cast<size_t>(b) * (draft_len + 1) + pos] = best;
            if (ws_z) {
                ws_z[static_cast<size_t>(b) * (draft_len + 1) + pos] = 0.0f;
            }
            if (pos < draft_len) {
                int32_t x = draft_tokens[static_cast<size_t>(b) * draft_len + pos];
                uint8_t ok = (x == best) ? 1 : 0;
                size_t idx = static_cast<size_t>(b) * draft_len + pos;
                ws_flags[idx] = ok;
                if (raw_accept_flags) {
                    raw_accept_flags[idx] = ok;
                }
                if (accept_probs) {
                    accept_probs[idx] = ok ? 1.0f : 0.0f;
                }
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    const float* ext_r = external_resample_u ? (external_resample_u + b) : nullptr;
    float lse_p = 0.0f;
    float lse_q = 0.0f;

    if (pos == draft_len) {
        lse_p = block_online_lse<T>(p_row, vocab_size, inv_temp, smem_m, smem_d);
        float z_val = 0.0f;
        int32_t picked = sample_stage4_inverse_cdf<T>(
            p_ctx, q_ctx, pos, draft_len, vocab_size, inv_temp, lse_p, 0.0f,
            rng, global_row, ext_r, &scan_smem, ws_z ? &z_val : nullptr);
        if (threadIdx.x == 0) {
            ws_cand_tokens[static_cast<size_t>(b) * (draft_len + 1) + pos] = picked;
            if (ws_z) {
                ws_z[static_cast<size_t>(b) * (draft_len + 1) + pos] = z_val;
            }
        }
        return;
    }

    const T* q_row = q_ctx + static_cast<size_t>(pos) * vocab_size;
    int32_t x = draft_tokens[static_cast<size_t>(b) * draft_len + pos];
    const float* ext_a = external_accept_u ? (external_accept_u + static_cast<size_t>(b) * draft_len) : nullptr;
    eval_position_accept<T>(
        p_row, q_row, vocab_size, x, inv_temp, rng, global_row, pos, ext_a,
        smem_m, smem_d, &smem_ok, &smem_ap, &lse_p, &lse_q);
    if (threadIdx.x == 0) {
        size_t idx = static_cast<size_t>(b) * draft_len + pos;
        ws_flags[idx] = smem_ok ? 1 : 0;
        if (raw_accept_flags) {
            raw_accept_flags[idx] = smem_ok ? 1 : 0;
        }
        if (accept_probs) {
            accept_probs[idx] = smem_ap;
        }
    }
    __syncthreads();

    float z_val = 0.0f;
    int32_t picked = sample_stage4_inverse_cdf<T>(
        p_ctx, q_ctx, pos, draft_len, vocab_size, inv_temp, lse_p, lse_q,
        rng, global_row, ext_r, &scan_smem, ws_z ? &z_val : nullptr);
    if (threadIdx.x == 0) {
        ws_cand_tokens[static_cast<size_t>(b) * (draft_len + 1) + pos] = picked;
        if (ws_z) {
            ws_z[static_cast<size_t>(b) * (draft_len + 1) + pos] = z_val;
        }
    }
}

__global__ void fused_one_launch_pos_epilogue_kernel(
    int32_t batch_size,
    int32_t draft_len,
    const int32_t* ws_cand_tokens,
    const uint8_t* ws_flags,
    const float* ws_z,
    int32_t* accepted_counts,
    int32_t* next_tokens,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t lane = threadIdx.x & 31;
    uint8_t flag = (lane < draft_len) ? ws_flags[static_cast<size_t>(b) * draft_len + lane] : 1;
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, flag != 0);
    if (lane == 0) {
        int32_t n = warp_first_reject(mask, draft_len);
        accepted_counts[b] = n;
        next_tokens[b] = ws_cand_tokens[static_cast<size_t>(b) * (draft_len + 1) + n];
        if (residual_mass && ws_z) {
            residual_mass[b] = ws_z[static_cast<size_t>(b) * (draft_len + 1) + n];
        }
    }
}

template <typename T>
__device__ __forceinline__ float smem_tree_lse(
    const T* logits, int32_t vocab_size, float inv_temp, float* smem_m, float* smem_d) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    OnlinePair local = {-INFINITY, 0.0f};
    for (int32_t v = tid; v < vocab_size; v += stride) {
        float val = to_float(logits[v]);
        if (!is_neg_inf(val)) {
            local = combine_online(local, {val * inv_temp, 1.0f});
        }
    }
    smem_m[tid] = local.m;
    smem_d[tid] = local.d;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            OnlinePair res = combine_online({smem_m[tid], smem_d[tid]}, {smem_m[tid + s], smem_d[tid + s]});
            smem_m[tid] = res.m;
            smem_d[tid] = res.d;
        }
        __syncthreads();
    }
    float m = smem_m[0];
    float d = smem_d[0];
    __syncthreads();
    return is_neg_inf(m) ? -INFINITY : (m + logf(d));
}

template <typename T, bool Residual>
__device__ __forceinline__ int32_t smem_blelloch_inverse_cdf(
    const T* p_logits,
    const T* q_logits,
    int32_t vocab_size,
    float inv_temp,
    float lse_p,
    float lse_q,
    float u,
    float* smem_scan,
    int32_t* smem_int,
    float* out_z = nullptr) {
    int tid = threadIdx.x;
    int n_threads = blockDim.x;
    int32_t chunk = (vocab_size + n_threads - 1) / n_threads;
    int32_t v_start = tid * chunk;
    int32_t v_end = v_start + chunk;
    if (v_end > vocab_size) {
        v_end = vocab_size;
    }

    float local_sum = 0.0f;
    int32_t local_last = -1;
    for (int32_t v = v_start; v < v_end; ++v) {
        float lp = to_float(p_logits[v]);
        float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
        float w = pv;
        if constexpr (Residual) {
            float lq = to_float(q_logits[v]);
            float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
            w = pv - qv;
        }
        if (w > 0.0f) {
            local_sum += w;
            local_last = v;
        }
    }

    smem_scan[tid] = local_sum;
    smem_int[tid] = local_last;
    __syncthreads();

    // Blelloch up-sweep
    for (int offset = 1; offset < n_threads; offset <<= 1) {
        int idx = (tid + 1) * (offset << 1) - 1;
        if (idx < n_threads) {
            smem_scan[idx] += smem_scan[idx - offset];
        }
        __syncthreads();
    }
    float total_z = smem_scan[n_threads - 1];
    __syncthreads();
    if (tid == 0) {
        smem_scan[n_threads - 1] = 0.0f;
        if (out_z) {
            *out_z = total_z;
        }
    }
    __syncthreads();

    // Blelloch down-sweep
    for (int offset = n_threads >> 1; offset > 0; offset >>= 1) {
        int idx = (tid + 1) * (offset << 1) - 1;
        if (idx < n_threads) {
            float t = smem_scan[idx - offset];
            smem_scan[idx - offset] = smem_scan[idx];
            smem_scan[idx] += t;
        }
        __syncthreads();
    }

    for (int s = n_threads >> 1; s > 0; s >>= 1) {
        if (tid < s && smem_int[tid + s] > smem_int[tid]) {
            smem_int[tid] = smem_int[tid + s];
        }
        __syncthreads();
    }
    int32_t last_pos = smem_int[0];
    __syncthreads();

    if (total_z <= 0.0f || last_pos < 0) {
        return -1;
    }

    float thread_excl = smem_scan[tid];
    float thread_incl = thread_excl + local_sum;
    float thresh = u * total_z;
    bool hit = (local_last >= 0) && (thread_incl > thresh);
    smem_int[tid] = hit ? tid : n_threads;
    __syncthreads();

    for (int s = n_threads >> 1; s > 0; s >>= 1) {
        if (tid < s && smem_int[tid + s] < smem_int[tid]) {
            smem_int[tid] = smem_int[tid + s];
        }
        __syncthreads();
    }
    int32_t win_tid = smem_int[0];
    if (tid == 0) {
        smem_int[0] = last_pos;
    }
    __syncthreads();

    if (tid == win_tid) {
        float cdf = thread_excl;
        int32_t picked = local_last;
        for (int32_t v = v_start; v < v_end; ++v) {
            float lp = to_float(p_logits[v]);
            float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
            float w = pv;
            if constexpr (Residual) {
                float lq = to_float(q_logits[v]);
                float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                w = pv - qv;
            }
            if (w > 0.0f) {
                cdf += w;
                if (cdf > thresh) {
                    picked = v;
                    break;
                }
            }
        }
        smem_int[0] = picked;
    }
    __syncthreads();
    return smem_int[0];
}

template <typename T>
__global__ void fused_shared_mem_reduce_kernel(
    const T* target_logits,
    const T* draft_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    const float* external_accept_u,
    const float* external_resample_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    int32_t* accepted_counts,
    int32_t* next_tokens,
    uint8_t* raw_accept_flags,
    float* accept_probs,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            accepted_counts[b] = 0;
            next_tokens[b] = 0;
        }
        return;
    }

    __shared__ float smem_m[1024];
    __shared__ float smem_d[1024];
    __shared__ int32_t smem_i[1024];
    __shared__ float smem_lse_p[32];
    __shared__ float smem_lse_q[32];
    __shared__ uint32_t smem_flags;

    if (threadIdx.x == 0) {
        smem_flags = 0u;
    }
    __syncthreads();

    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * vocab_size;
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * vocab_size;
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const T* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;

    if (temperature == 0.0f) {
        int32_t n = draft_len;
        int32_t greedy_tok = 0;
        for (int32_t i = 0; i < draft_len; ++i) {
            const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
            int32_t best = block_argmax_logits<T>(p_row, vocab_size, smem_m, smem_i);
            bool ok = (d_row[i] == best);
            if (threadIdx.x == 0) {
                if (raw_accept_flags) {
                    raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
                }
                if (accept_probs) {
                    accept_probs[static_cast<size_t>(b) * draft_len + i] = ok ? 1.0f : 0.0f;
                }
            }
            if (!ok && n == draft_len) {
                n = i;
                greedy_tok = best;
                if (!raw_accept_flags && !accept_probs) {
                    break;
                }
            }
        }
        if (n == draft_len) {
            const T* p_last = p_ctx + static_cast<size_t>(draft_len) * vocab_size;
            greedy_tok = block_argmax_logits<T>(p_last, vocab_size, smem_m, smem_i);
        }
        if (threadIdx.x == 0) {
            accepted_counts[b] = n;
            next_tokens[b] = greedy_tok;
            if (residual_mass) {
                residual_mass[b] = 0.0f;
            }
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    const float* ext_a = external_accept_u ? (external_accept_u + static_cast<size_t>(b) * draft_len) : nullptr;
    for (int32_t i = 0; i < draft_len; ++i) {
        const T* p_row = p_ctx + static_cast<size_t>(i) * vocab_size;
        const T* q_row = q_ctx + static_cast<size_t>(i) * vocab_size;
        float lse_p = smem_tree_lse<T>(p_row, vocab_size, inv_temp, smem_m, smem_d);
        float lse_q = smem_tree_lse<T>(q_row, vocab_size, inv_temp, smem_m, smem_d);
        if (threadIdx.x == 0) {
            smem_lse_p[i] = lse_p;
            smem_lse_q[i] = lse_q;
            int32_t x = d_row[i];
            bool ok = false;
            float ap = 0.0f;
            if (x >= 0 && x < vocab_size) {
                float lp = to_float(p_row[x]);
                float lq = to_float(q_row[x]);
                if (is_neg_inf(lp)) {
                    ok = false;
                    ap = 0.0f;
                } else if (is_neg_inf(lq)) {
                    ok = true;
                    ap = 1.0f;
                } else {
                    float log_ratio = (lp * inv_temp - lse_p) - (lq * inv_temp - lse_q);
                    ap = (log_ratio >= 0.0f) ? 1.0f : expf(log_ratio);
                    float u = ext_a
                        ? ext_a[i]
                        : philox_uniform24(rng, global_row, i, RngPurpose::AcceptUniform);
                    ok = (log_ratio >= 0.0f || u == 0.0f) ? true : (logf(u) < log_ratio);
                }
            }
            if (ok) {
                smem_flags |= (1u << i);
            }
            if (raw_accept_flags) {
                raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
            }
            if (accept_probs) {
                accept_probs[static_cast<size_t>(b) * draft_len + i] = ap;
            }
        }
        __syncthreads();
    }

    int32_t n = warp_first_reject(smem_flags, draft_len);
    if (threadIdx.x == 0) {
        accepted_counts[b] = n;
    }

    float u_res = external_resample_u
        ? external_resample_u[b]
        : philox_uniform24(rng, global_row, n, RngPurpose::ResampleUniform);
    const T* p_n = p_ctx + static_cast<size_t>(n) * vocab_size;
    float z_val = 0.0f;
    int32_t picked = -1;

    if (n == draft_len) {
        float lse_p_k = smem_tree_lse<T>(p_n, vocab_size, inv_temp, smem_m, smem_d);
        picked = smem_blelloch_inverse_cdf<T, false>(
            p_n, nullptr, vocab_size, inv_temp, lse_p_k, 0.0f, u_res, smem_m, smem_i);
        z_val = 1.0f;
    } else {
        const T* q_n = q_ctx + static_cast<size_t>(n) * vocab_size;
        picked = smem_blelloch_inverse_cdf<T, true>(
            p_n, q_n, vocab_size, inv_temp, smem_lse_p[n], smem_lse_q[n],
            u_res, smem_m, smem_i, residual_mass ? &z_val : nullptr);
        if (picked < 0) {
            picked = smem_blelloch_inverse_cdf<T, false>(
                p_n, nullptr, vocab_size, inv_temp, smem_lse_p[n], 0.0f, u_res, smem_m, smem_i);
        }
    }
    if (threadIdx.x == 0) {
        next_tokens[b] = picked >= 0 ? picked : 0;
        if (residual_mass) {
            residual_mass[b] = z_val;
        }
    }
}

inline int32_t clamp_tpb(int32_t tpb) {
    if (tpb <= 0) {
        return 256;
    }
    if (tpb < 32) {
        return 32;
    }
    if (tpb > 1024) {
        return 1024;
    }
    return tpb;
}

inline int32_t pow2_tpb(int32_t tpb) {
    int32_t v = clamp_tpb(tpb);
    int32_t p = 32;
    while ((p << 1) <= v) {
        p <<= 1;
    }
    return p;
}

template <typename T>
Status launch_fused_impl(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int32_t tpb = clamp_tpb(params.launch.threads_per_block);
    int32_t b = params.batch_size;
    int32_t k = params.draft_len;

    const T* p_ptr = static_cast<const T*>(params.target_logits);
    const T* q_ptr = static_cast<const T*>(params.draft_logits);

    switch (params.variant) {
        case KernelVariant::FusedOneLaunchBlockPerRow: {
            fused_one_launch_row_kernel<T, false><<<b, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                out.accepted_counts, out.next_tokens,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        case KernelVariant::FusedGumbelMax: {
            fused_one_launch_row_kernel<T, true><<<b, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                out.accepted_counts, out.next_tokens,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        case KernelVariant::FusedSharedMemReduce: {
            int32_t p2 = pow2_tpb(tpb);
            fused_shared_mem_reduce_kernel<T><<<b, p2, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                out.accepted_counts, out.next_tokens,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        case KernelVariant::FusedTwoLaunchBlockPerRow: {
            float* ws_lse_p = static_cast<float*>(params.workspace);
            float* ws_lse_q = ws_lse_p + b;
            fused_two_launch_row_stage1_kernel<T><<<b, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.num_contexts, b, k, params.vocab_size,
                params.temperature, params.rng, out.accepted_counts, ws_lse_p, ws_lse_q,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr);
            fused_two_launch_row_stage2_kernel<T><<<b, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.row_indices, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                out.accepted_counts, ws_lse_p, ws_lse_q, out.next_tokens,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        case KernelVariant::FusedTwoLaunchBlockPerPos: {
            size_t lp_count = static_cast<size_t>(b) * (k + 1);
            size_t lq_count = static_cast<size_t>(b) * k;
            float* ws_lse_p = static_cast<float*>(params.workspace);
            float* ws_lse_q = ws_lse_p + lp_count;
            uint8_t* ws_flags = reinterpret_cast<uint8_t*>(ws_lse_q + lq_count);
            dim3 grid1(b, k + 1);
            fused_pos_stage1_kernel<T><<<grid1, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.num_contexts, b, k, params.vocab_size,
                params.temperature, params.rng, ws_lse_p, ws_lse_q, ws_flags,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr);
            fused_pos_stage2_kernel<T><<<b, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.row_indices, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                ws_lse_p, ws_lse_q, ws_flags, out.accepted_counts, out.next_tokens,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        case KernelVariant::FusedOneLaunchBlockPerPos: {
            size_t cand_count = static_cast<size_t>(b) * (k + 1);
            int32_t* ws_cand = static_cast<int32_t*>(params.workspace);
            float* ws_z = reinterpret_cast<float*>(ws_cand + cand_count);
            uint8_t* ws_flags = reinterpret_cast<uint8_t*>(ws_z + cand_count);
            dim3 grid1(b, k + 1);
            fused_one_launch_pos_kernel<T><<<grid1, tpb, 0, cu_stream>>>(
                p_ptr, q_ptr, params.draft_tokens, params.row_indices,
                params.external_accept_u, params.external_resample_u,
                params.num_contexts, b, k, params.vocab_size, params.temperature, params.rng,
                ws_cand, ws_flags, diag && diag->residual_mass ? ws_z : nullptr,
                diag ? diag->raw_accept_flags : nullptr,
                diag ? diag->accept_probs : nullptr);
            fused_one_launch_pos_epilogue_kernel<<<b, 32, 0, cu_stream>>>(
                b, k, ws_cand, ws_flags, diag && diag->residual_mass ? ws_z : nullptr,
                out.accepted_counts, out.next_tokens,
                diag ? diag->residual_mass : nullptr);
            break;
        }
        default:
            return Status::UnsupportedVariant;
    }

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? Status::Ok : Status::CudaError;
}

}

Status launch_fused_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    switch (params.dtype) {
        case DType::F32: return launch_fused_impl<float>(params, out, diag, stream);
        case DType::F16: return launch_fused_impl<__half>(params, out, diag, stream);
        case DType::BF16: return launch_fused_impl<__nv_bfloat16>(params, out, diag, stream);
    }
    return Status::UnsupportedDType;
}

}
