#include "specverify/specverify.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "cuda_primitives.cuh"
#include "philox.cuh"

namespace specverify {

namespace {

template <typename T>
__global__ void sample_categorical_kernel(
    const T* logits,
    const int32_t* row_indices,
    const float* external_u,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t num_positions,
    int32_t vocab_size,
    float temperature,
    RngConfig rng,
    RngPurpose purpose,
    SampleMethod method,
    int32_t* out_tokens) {
    int32_t idx = static_cast<int32_t>(blockIdx.x);
    int32_t total = batch_size * num_positions;
    if (idx >= total) {
        return;
    }
    int32_t b = idx / num_positions;
    int32_t pos = idx % num_positions;
    int32_t ctx = row_indices ? row_indices[b] : b;
    if (ctx < 0 || ctx >= num_contexts) {
        if (threadIdx.x == 0) {
            out_tokens[idx] = 0;
        }
        return;
    }

    __shared__ float smem_m[32];
    __shared__ float smem_d[32];
    __shared__ int32_t smem_i[32];
    __shared__ BlockPrefixScanSmem scan_smem;

    size_t row_off = (static_cast<size_t>(ctx) * num_positions + pos) * vocab_size;
    const T* row = logits + row_off;

    if (temperature == 0.0f) {
        int32_t best = block_argmax_logits<T>(row, vocab_size, smem_m, smem_i);
        if (threadIdx.x == 0) {
            out_tokens[idx] = best;
        }
        return;
    }

    float inv_temp = 1.0f / temperature;
    float lse = block_online_lse<T>(row, vocab_size, inv_temp, smem_m, smem_d);
    uint64_t global_row = rng.row_offset + static_cast<uint64_t>(b);

    int32_t picked = 0;
    if (method == SampleMethod::GumbelMax) {
        picked = block_sample_gumbel_max<T, false>(
            row, nullptr, vocab_size, inv_temp, lse, 0.0f, rng, global_row, pos, smem_m, smem_i);
    } else {
        float u = external_u ? external_u[idx] : philox_uniform24(rng, global_row, pos, purpose);
        picked = block_sample_inverse_cdf<T, false>(
            row, nullptr, vocab_size, inv_temp, lse, 0.0f, u, &scan_smem);
    }
    if (threadIdx.x == 0) {
        out_tokens[idx] = picked >= 0 ? picked : 0;
    }
}

template <typename T>
Status launch_sample_categorical(
    const SampleParams& params, int32_t* out_tokens, void* stream) {
    int32_t total = params.batch_size * params.num_positions;
    int32_t tpb = params.launch.threads_per_block > 0 ? params.launch.threads_per_block : 256;
    if (tpb > 1024) {
        tpb = 1024;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    sample_categorical_kernel<T><<<total, tpb, 0, cu_stream>>>(
        static_cast<const T*>(params.logits),
        params.row_indices,
        params.external_u,
        params.num_contexts,
        params.batch_size,
        params.num_positions,
        params.vocab_size,
        params.temperature,
        params.rng,
        params.purpose,
        params.method,
        out_tokens);
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? Status::Ok : Status::CudaError;
}

}

Status sample_categorical(const SampleParams& params, int32_t* out_tokens, void* stream) {
    if (params.num_contexts <= 0 || params.batch_size <= 0 || params.num_positions <= 0 || params.vocab_size <= 0) {
        return Status::InvalidArg;
    }
    if (params.temperature < 0.0f || !params.logits || !out_tokens) {
        return Status::InvalidArg;
    }
    if (params.method != SampleMethod::InverseCdf && params.method != SampleMethod::GumbelMax) {
        return Status::NotImplemented;
    }

    switch (params.dtype) {
        case DType::F32: return launch_sample_categorical<float>(params, out_tokens, stream);
        case DType::F16: return launch_sample_categorical<__half>(params, out_tokens, stream);
        case DType::BF16: return launch_sample_categorical<__nv_bfloat16>(params, out_tokens, stream);
    }
    return Status::UnsupportedDType;
}

}
