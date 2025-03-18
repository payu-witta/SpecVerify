#include "specverify/specverify.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "philox.cuh"

namespace specverify {

Status host_sequential_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag);

namespace {

__device__ inline float logit_prob(float logit, float inv_temp, float lse) {
    if (!isfinite(logit) && logit < 0.0f) {
        return 0.0f;
    }
    return expf(logit * inv_temp - lse);
}

__device__ inline float compute_lse(const float* logits, int32_t vocab_size, float inv_temp) {
    float max_val = -INFINITY;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float val = logits[v];
        if (!isfinite(val) && val < 0.0f) {
            continue;
        }
        float scaled = val * inv_temp;
        if (scaled > max_val) {
            max_val = scaled;
        }
    }
    if (!isfinite(max_val)) {
        return -INFINITY;
    }
    float sum_exp = 0.0f;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float val = logits[v];
        if (!isfinite(val) && val < 0.0f) {
            continue;
        }
        sum_exp += expf(val * inv_temp - max_val);
    }
    return max_val + logf(sum_exp);
}

__device__ inline int32_t argmax_logits(const float* logits, int32_t vocab_size) {
    int32_t best_idx = 0;
    float best_val = logits[0];
    for (int32_t v = 1; v < vocab_size; ++v) {
        float val = logits[v];
        if (val > best_val) {
            best_val = val;
            best_idx = v;
        }
    }
    return best_idx;
}

__device__ inline int32_t sample_from_probs_p(
    const float* p_logits, int32_t vocab_size, float inv_temp, float lse_p, float u) {
    float sum_p = 0.0f;
    int32_t last_pos = 0;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float pv = logit_prob(p_logits[v], inv_temp, lse_p);
        if (pv > 0.0f) {
            sum_p += pv;
            last_pos = v;
        }
    }
    if (sum_p <= 0.0f) {
        return 0;
    }
    float thresh = u * sum_p;
    float cdf = 0.0f;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float pv = logit_prob(p_logits[v], inv_temp, lse_p);
        if (pv > 0.0f) {
            cdf += pv;
            if (cdf > thresh) {
                return v;
            }
        }
    }
    return last_pos;
}

__global__ void philox_batch_kernel(
    uint32_t k0, uint32_t k1, const uint32_t* counters, uint32_t* out, int32_t count) {
    int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const uint32_t* c = counters + static_cast<size_t>(idx) * 4;
    uint32_t* o = out + static_cast<size_t>(idx) * 4;
    philox4x32_10_block(c[0], c[1], c[2], c[3], k0, k1, o);
}

__global__ void naive_pilot_verify_kernel(
    const float* target_logits,
    const float* draft_logits,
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
    int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch_size) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        accepted_counts[b] = 0;
        next_tokens[b] = 0;
        return;
    }

    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    size_t p_stride_ctx = static_cast<size_t>(draft_len + 1) * static_cast<size_t>(vocab_size);
    size_t q_stride_ctx = static_cast<size_t>(draft_len) * static_cast<size_t>(vocab_size);
    const float* p_ctx = target_logits + static_cast<size_t>(ctx) * p_stride_ctx;
    const float* q_ctx = draft_logits + static_cast<size_t>(ctx) * q_stride_ctx;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * static_cast<size_t>(draft_len);

    int32_t n = draft_len;
    int32_t greedy_tok = 0;

    if (temperature == 0.0f) {
        for (int32_t i = 0; i < draft_len; ++i) {
            const float* p_row = p_ctx + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
            int32_t best = argmax_logits(p_row, vocab_size);
            int32_t x = d_row[i];
            bool ok = (x == best);
            if (raw_accept_flags) {
                raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
            }
            if (accept_probs) {
                accept_probs[static_cast<size_t>(b) * draft_len + i] = ok ? 1.0f : 0.0f;
            }
            if (!ok) {
                n = i;
                greedy_tok = best;
                break;
            }
        }
        accepted_counts[b] = n;
        if (n == draft_len) {
            const float* p_last = p_ctx + static_cast<size_t>(draft_len) * static_cast<size_t>(vocab_size);
            greedy_tok = argmax_logits(p_last, vocab_size);
        }
        if (residual_mass) {
            residual_mass[b] = 0.0f;
        }
        next_tokens[b] = greedy_tok;
        return;
    }

    float inv_temp = 1.0f / temperature;
    for (int32_t i = 0; i < draft_len; ++i) {
        const float* p_row = p_ctx + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        const float* q_row = q_ctx + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        int32_t x = d_row[i];
        bool ok = false;
        float ap = 0.0f;

        if (x >= 0 && x < vocab_size) {
            float lp = p_row[x];
            float lq = q_row[x];
            if (!isfinite(lp) && lp < 0.0f) {
                ok = false;
                ap = 0.0f;
            } else if (!isfinite(lq) && lq < 0.0f) {
                ok = true;
                ap = 1.0f;
            } else {
                float lse_p = compute_lse(p_row, vocab_size, inv_temp);
                float lse_q = compute_lse(q_row, vocab_size, inv_temp);
                float log_ratio = (lp * inv_temp - lse_p) - (lq * inv_temp - lse_q);
                ap = (log_ratio >= 0.0f) ? 1.0f : expf(log_ratio);
                float u = external_accept_u
                    ? external_accept_u[static_cast<size_t>(b) * draft_len + i]
                    : philox_uniform24(rng, global_row, i, RngPurpose::AcceptUniform);
                if (log_ratio >= 0.0f || u == 0.0f) {
                    ok = true;
                } else {
                    ok = (logf(u) < log_ratio);
                }
            }
        }
        if (raw_accept_flags) {
            raw_accept_flags[static_cast<size_t>(b) * draft_len + i] = ok ? 1 : 0;
        }
        if (accept_probs) {
            accept_probs[static_cast<size_t>(b) * draft_len + i] = ap;
        }
        if (!ok && n == draft_len) {
            n = i;
        }
    }

    accepted_counts[b] = n;
    float u_res = external_resample_u
        ? external_resample_u[b]
        : philox_uniform24(rng, global_row, n, RngPurpose::ResampleUniform);
    const float* p_n = p_ctx + static_cast<size_t>(n) * static_cast<size_t>(vocab_size);
    float lse_p = compute_lse(p_n, vocab_size, inv_temp);

    if (n == draft_len) {
        if (residual_mass) {
            residual_mass[b] = 1.0f;
        }
        next_tokens[b] = sample_from_probs_p(p_n, vocab_size, inv_temp, lse_p, u_res);
        return;
    }

    const float* q_n = q_ctx + static_cast<size_t>(n) * static_cast<size_t>(vocab_size);
    float lse_q = compute_lse(q_n, vocab_size, inv_temp);
    float z = 0.0f;
    int32_t last_pos = 0;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float pv = logit_prob(p_n[v], inv_temp, lse_p);
        float qv = logit_prob(q_n[v], inv_temp, lse_q);
        float w = pv - qv;
        if (w > 0.0f) {
            z += w;
            last_pos = v;
        }
    }
    if (residual_mass) {
        residual_mass[b] = z;
    }
    if (z <= 0.0f) {
        next_tokens[b] = sample_from_probs_p(p_n, vocab_size, inv_temp, lse_p, u_res);
        return;
    }
    float thresh = u_res * z;
    float cdf = 0.0f;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float pv = logit_prob(p_n[v], inv_temp, lse_p);
        float qv = logit_prob(q_n[v], inv_temp, lse_q);
        float w = pv - qv;
        if (w > 0.0f) {
            cdf += w;
            if (cdf > thresh) {
                next_tokens[b] = v;
                return;
            }
        }
    }
    next_tokens[b] = last_pos;
}

}

Status launch_naive_pilot_verify(
    const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    if (params.dtype != DType::F32) {
        return Status::UnsupportedDType;
    }

    int32_t tpb = params.launch.threads_per_block > 0 ? params.launch.threads_per_block : 128;
    int32_t blocks = (params.batch_size + tpb - 1) / tpb;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    naive_pilot_verify_kernel<<<blocks, tpb, 0, cu_stream>>>(
        static_cast<const float*>(params.target_logits),
        static_cast<const float*>(params.draft_logits),
        params.draft_tokens,
        params.row_indices,
        params.external_accept_u,
        params.external_resample_u,
        params.num_contexts,
        params.batch_size,
        params.draft_len,
        params.vocab_size,
        params.temperature,
        params.rng,
        out.accepted_counts,
        out.next_tokens,
        diag ? diag->raw_accept_flags : nullptr,
        diag ? diag->accept_probs : nullptr,
        diag ? diag->residual_mass : nullptr);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? Status::Ok : Status::CudaError;
}

Status philox4x32_10_batch(
    uint64_t seed, const uint32_t* counters, uint32_t* out, int32_t count, bool on_device, void* stream) {
    if (count <= 0 || !counters || !out) {
        return Status::InvalidArg;
    }
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    if (!on_device) {
        for (int32_t i = 0; i < count; ++i) {
            const uint32_t* c = counters + static_cast<size_t>(i) * 4;
            uint32_t* o = out + static_cast<size_t>(i) * 4;
            philox4x32_10_block(c[0], c[1], c[2], c[3], k0, k1, o);
        }
        return Status::Ok;
    }

    int32_t tpb = 256;
    int32_t blocks = (count + tpb - 1) / tpb;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    philox_batch_kernel<<<blocks, tpb, 0, cu_stream>>>(k0, k1, counters, out, count);
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? Status::Ok : Status::CudaError;
}

}
