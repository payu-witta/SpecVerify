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
__global__ void unfused_softmax_kernel(
    const T* logits,
    const int32_t* row_indices,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t num_pos,
    int32_t vocab_size,
    float inv_temp,
    float* out_probs) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    int32_t pos = static_cast<int32_t>(blockIdx.y);
    if (b >= batch_size || pos >= num_pos) {
        return;
    }
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        return;
    }

    __shared__ float smem_m[32];
    __shared__ float smem_d[32];

    const T* row = logits + (static_cast<size_t>(ctx) * num_pos + pos) * vocab_size;
    float* dst = out_probs + (static_cast<size_t>(b) * num_pos + pos) * vocab_size;
    float lse = block_online_lse<T>(row, vocab_size, inv_temp, smem_m, smem_d);

    for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = to_float(row[v]);
        dst[v] = is_neg_inf(val) ? 0.0f : expf(val * inv_temp - lse);
    }
}

__global__ void unfused_accept_kernel(
    const float* p_probs,
    const float* q_probs,
    const int32_t* draft_tokens,
    const float* external_accept_u,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    RngConfig rng,
    uint8_t* ws_flags,
    uint8_t* raw_accept_flags,
    float* accept_probs) {
    int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t total = batch_size * draft_len;
    if (idx >= total) {
        return;
    }
    int32_t b = idx / draft_len;
    int32_t i = idx % draft_len;
    int32_t x = draft_tokens[idx];

    bool ok = false;
    float ap = 0.0f;
    if (x >= 0 && x < vocab_size) {
        float pv = p_probs[(static_cast<size_t>(b) * (draft_len + 1) + i) * vocab_size + x];
        float qv = q_probs[(static_cast<size_t>(b) * draft_len + i) * vocab_size + x];
        if (pv <= 0.0f) {
            ok = false;
            ap = 0.0f;
        } else if (qv <= 0.0f) {
            ok = true;
            ap = 1.0f;
        } else {
            float ratio = pv / qv;
            ap = ratio >= 1.0f ? 1.0f : ratio;
            uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
            float u = external_accept_u
                ? external_accept_u[idx]
                : philox_uniform24(rng, global_row, i, RngPurpose::AcceptUniform);
            ok = (ratio >= 1.0f || u == 0.0f) ? true : (u < ratio);
        }
    }
    ws_flags[idx] = ok ? 1 : 0;
    if (raw_accept_flags) {
        raw_accept_flags[idx] = ok ? 1 : 0;
    }
    if (accept_probs) {
        accept_probs[idx] = ap;
    }
}

__global__ void unfused_prefix_and_kernel(
    int32_t batch_size,
    int32_t draft_len,
    const uint8_t* ws_flags,
    int32_t* accepted_counts) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t lane = threadIdx.x & 31;
    uint8_t flag = (lane < draft_len) ? ws_flags[static_cast<size_t>(b) * draft_len + lane] : 1;
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, flag != 0);
    if (lane == 0) {
        uint32_t reject_mask = (~mask) & ((draft_len == 32) ? 0xFFFFFFFFu : ((1u << draft_len) - 1u));
        accepted_counts[b] = (reject_mask == 0u) ? draft_len : (__ffs(reject_mask) - 1);
    }
}

__global__ void unfused_residual_sample_kernel(
    const float* p_probs,
    const float* q_probs,
    const float* external_resample_u,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    RngConfig rng,
    const int32_t* accepted_counts,
    float* ws_res_weights,
    int32_t* next_tokens,
    float* residual_mass) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }
    int32_t n = accepted_counts[b];
    const float* p_row = p_probs + (static_cast<size_t>(b) * (draft_len + 1) + n) * vocab_size;
    float* w_row = ws_res_weights + static_cast<size_t>(b) * vocab_size;

    if (n == draft_len) {
        for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            w_row[v] = p_row[v];
        }
    } else {
        const float* q_row = q_probs + (static_cast<size_t>(b) * draft_len + n) * vocab_size;
        for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float diff = p_row[v] - q_row[v];
            w_row[v] = diff > 0.0f ? diff : 0.0f;
        }
    }
    __syncthreads();

    __shared__ BlockPrefixScanSmem scan_smem;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    int32_t chunk = (vocab_size + blockDim.x - 1) / blockDim.x;
    int32_t v_start = tid * chunk;
    int32_t v_end = v_start + chunk;
    if (v_end > vocab_size) {
        v_end = vocab_size;
    }

    float local_sum = 0.0f;
    int32_t local_last = -1;
    for (int32_t v = v_start; v < v_end; ++v) {
        float w = w_row[v];
        if (w > 0.0f) {
            local_sum += w;
            local_last = v;
        }
    }

    float warp_incl = warp_inclusive_scan(local_sum);
    if (lane == 31) {
        scan_smem.warp_totals[wid] = warp_incl;
    }
    __syncthreads();
    if (wid == 0) {
        float wt = (lane < num_warps) ? scan_smem.warp_totals[lane] : 0.0f;
        float wp_incl = warp_inclusive_scan(wt);
        if (lane < num_warps) {
            scan_smem.warp_prefixes[lane] = wp_incl - wt;
        }
        if (lane == 31) {
            scan_smem.total_z = wp_incl;
        }
    }
    __syncthreads();

    float total_z = scan_smem.total_z;
    if (residual_mass && tid == 0) {
        residual_mass[b] = (n == draft_len) ? 1.0f : total_z;
    }
    int32_t last_pos = block_reduce_max_i32(local_last, scan_smem.int_buf);

    if (total_z <= 0.0f || last_pos < 0) {
        // Fallback to p_row
        local_sum = 0.0f;
        local_last = -1;
        for (int32_t v = v_start; v < v_end; ++v) {
            float w = p_row[v];
            if (w > 0.0f) {
                local_sum += w;
                local_last = v;
            }
        }
        warp_incl = warp_inclusive_scan(local_sum);
        if (lane == 31) {
            scan_smem.warp_totals[wid] = warp_incl;
        }
        __syncthreads();
        if (wid == 0) {
            float wt = (lane < num_warps) ? scan_smem.warp_totals[lane] : 0.0f;
            float wp_incl = warp_inclusive_scan(wt);
            if (lane < num_warps) {
                scan_smem.warp_prefixes[lane] = wp_incl - wt;
            }
            if (lane == 31) {
                scan_smem.total_z = wp_incl;
            }
        }
        __syncthreads();
        total_z = scan_smem.total_z;
        last_pos = block_reduce_max_i32(local_last, scan_smem.int_buf);
        if (total_z <= 0.0f || last_pos < 0) {
            if (tid == 0) {
                next_tokens[b] = 0;
            }
            return;
        }
        uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
        float u = external_resample_u
            ? external_resample_u[b]
            : philox_uniform24(rng, global_row, n, RngPurpose::ResampleUniform);
        float thresh = u * total_z;
        float thread_excl = scan_smem.warp_prefixes[wid] + (warp_incl - local_sum);
        float thread_incl = scan_smem.warp_prefixes[wid] + warp_incl;
        bool hit = (local_last >= 0) && (thread_incl > thresh);
        int32_t win_tid = block_reduce_min_i32(hit ? tid : blockDim.x, scan_smem.int_buf);
        if (tid == 0) {
            scan_smem.result = last_pos;
        }
        __syncthreads();
        if (tid == win_tid) {
            float cdf = thread_excl;
            int32_t picked = local_last;
            for (int32_t v = v_start; v < v_end; ++v) {
                float w = p_row[v];
                if (w > 0.0f) {
                    cdf += w;
                    if (cdf > thresh) {
                        picked = v;
                        break;
                    }
                }
            }
            scan_smem.result = picked;
        }
        __syncthreads();
        if (tid == 0) {
            next_tokens[b] = scan_smem.result;
        }
        return;
    }

    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);
    float u = external_resample_u
        ? external_resample_u[b]
        : philox_uniform24(rng, global_row, n, RngPurpose::ResampleUniform);
    float thresh = u * total_z;
    float thread_excl = scan_smem.warp_prefixes[wid] + (warp_incl - local_sum);
    float thread_incl = scan_smem.warp_prefixes[wid] + warp_incl;
    bool hit = (local_last >= 0) && (thread_incl > thresh);
    int32_t win_tid = block_reduce_min_i32(hit ? tid : blockDim.x, scan_smem.int_buf);
    if (tid == 0) {
        scan_smem.result = last_pos;
    }
    __syncthreads();
    if (tid == win_tid) {
        float cdf = thread_excl;
        int32_t picked = local_last;
        for (int32_t v = v_start; v < v_end; ++v) {
            float w = w_row[v];
            if (w > 0.0f) {
                cdf += w;
                if (cdf > thresh) {
                    picked = v;
                    break;
                }
            }
        }
        scan_smem.result = picked;
    }
    __syncthreads();
    if (tid == 0) {
        next_tokens[b] = scan_smem.result;
    }
}

template <typename T>
__global__ void unfused_greedy_kernel(
    const T* target_logits,
    const int32_t* draft_tokens,
    const int32_t* row_indices,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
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
        return;
    }
    __shared__ float smem_m[32];
    __shared__ int32_t smem_i[32];
    const T* p_ctx = target_logits + static_cast<size_t>(ctx) * (draft_len + 1) * vocab_size;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;
    int32_t n = draft_len;
    int32_t greedy_tok = 0;
    for (int32_t i = 0; i < draft_len; ++i) {
        int32_t best = block_argmax_logits<T>(p_ctx + static_cast<size_t>(i) * vocab_size, vocab_size, smem_m, smem_i);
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
        greedy_tok = block_argmax_logits<T>(
            p_ctx + static_cast<size_t>(draft_len) * vocab_size, vocab_size, smem_m, smem_i);
    }
    if (threadIdx.x == 0) {
        accepted_counts[b] = n;
        next_tokens[b] = greedy_tok;
        if (residual_mass) {
            residual_mass[b] = 0.0f;
        }
    }
}

template <typename T>
Status launch_unfused_impl(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int32_t tpb = params.launch.threads_per_block > 0 ? params.launch.threads_per_block : 256;
    if (tpb < 32) {
        tpb = 32;
    }
    if (tpb > 1024) {
        tpb = 1024;
    }

    int32_t b = params.batch_size;
    int32_t k = params.draft_len;
    int32_t v = params.vocab_size;

    if (params.temperature == 0.0f) {
        unfused_greedy_kernel<T><<<b, tpb, 0, cu_stream>>>(
            static_cast<const T*>(params.target_logits),
            params.draft_tokens,
            params.row_indices,
            params.num_contexts,
            b, k, v,
            out.accepted_counts,
            out.next_tokens,
            diag ? diag->raw_accept_flags : nullptr,
            diag ? diag->accept_probs : nullptr,
            diag ? diag->residual_mass : nullptr);
        cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? Status::Ok : Status::CudaError;
    }

    size_t p_elems = static_cast<size_t>(b) * (k + 1) * v;
    size_t q_elems = static_cast<size_t>(b) * k * v;
    size_t res_elems = static_cast<size_t>(b) * v;
    float* p_probs = static_cast<float*>(params.workspace);
    float* q_probs = p_probs + p_elems;
    float* res_weights = q_probs + q_elems;
    uint8_t* ws_flags = reinterpret_cast<uint8_t*>(res_weights + res_elems);

    float inv_temp = 1.0f / params.temperature;
    dim3 grid_p(b, k + 1);
    unfused_softmax_kernel<T><<<grid_p, tpb, 0, cu_stream>>>(
        static_cast<const T*>(params.target_logits), params.row_indices,
        params.num_contexts, b, k + 1, v, inv_temp, p_probs);

    dim3 grid_q(b, k);
    unfused_softmax_kernel<T><<<grid_q, tpb, 0, cu_stream>>>(
        static_cast<const T*>(params.draft_logits), params.row_indices,
        params.num_contexts, b, k, v, inv_temp, q_probs);

    int32_t total_bk = b * k;
    int32_t blocks_bk = (total_bk + 255) / 256;
    unfused_accept_kernel<<<blocks_bk, 256, 0, cu_stream>>>(
        p_probs, q_probs, params.draft_tokens, params.external_accept_u,
        b, k, v, params.rng, ws_flags,
        diag ? diag->raw_accept_flags : nullptr,
        diag ? diag->accept_probs : nullptr);

    unfused_prefix_and_kernel<<<b, 32, 0, cu_stream>>>(b, k, ws_flags, out.accepted_counts);

    unfused_residual_sample_kernel<<<b, tpb, 0, cu_stream>>>(
        p_probs, q_probs, params.external_resample_u,
        b, k, v, params.rng, out.accepted_counts, res_weights, out.next_tokens,
        diag ? diag->residual_mass : nullptr);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? Status::Ok : Status::CudaError;
}

}

Status launch_unfused_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    switch (params.dtype) {
        case DType::F32: return launch_unfused_impl<float>(params, out, diag, stream);
        case DType::F16: return launch_unfused_impl<__half>(params, out, diag, stream);
        case DType::BF16: return launch_unfused_impl<__nv_bfloat16>(params, out, diag, stream);
    }
    return Status::UnsupportedDType;
}

}
