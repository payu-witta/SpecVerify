#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "philox.cuh"
#include "specverify/types.hpp"

namespace specverify {

template <typename T>
__device__ __forceinline__ float to_float(T x);

template <>
__device__ __forceinline__ float to_float<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ bool is_neg_inf(float x) {
    return !isfinite(x) && x < 0.0f;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int32_t warp_reduce_max_i32(int32_t val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        if (other > val) {
            val = other;
        }
    }
    return val;
}

__device__ __forceinline__ int32_t warp_reduce_min_i32(int32_t val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        if (other < val) {
            val = other;
        }
    }
    return val;
}

struct OnlinePair {
    float m;
    float d;
};

__device__ __forceinline__ OnlinePair combine_online(OnlinePair a, OnlinePair b) {
    if (is_neg_inf(a.m)) {
        return b;
    }
    if (is_neg_inf(b.m)) {
        return a;
    }
    if (a.m >= b.m) {
        return {a.m, a.d + b.d * expf(b.m - a.m)};
    }
    return {b.m, b.d + a.d * expf(a.m - b.m)};
}

__device__ __forceinline__ void online_push(OnlinePair& acc, float scaled) {
    if (scaled > acc.m) {
        acc.d = is_neg_inf(acc.m) ? 1.0f : (acc.d * expf(acc.m - scaled) + 1.0f);
        acc.m = scaled;
    } else {
        acc.d += expf(scaled - acc.m);
    }
}

__device__ __forceinline__ OnlinePair warp_reduce_online(OnlinePair val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, val.m, offset);
        float od = __shfl_xor_sync(0xFFFFFFFFu, val.d, offset);
        val = combine_online(val, {om, od});
    }
    return val;
}

struct ArgmaxPair {
    float val;
    int32_t idx;
};

__device__ __forceinline__ ArgmaxPair combine_argmax(ArgmaxPair a, ArgmaxPair b) {
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) {
        return b;
    }
    return a;
}

__device__ __forceinline__ ArgmaxPair warp_reduce_argmax(ArgmaxPair val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val.val, offset);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, val.idx, offset);
        val = combine_argmax(val, {ov, oi});
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        float w = (lane < num_warps) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) {
            smem[0] = w;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int32_t block_reduce_max_i32(int32_t val, int32_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_max_i32(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        int32_t w = (lane < num_warps) ? smem[lane] : -1;
        w = warp_reduce_max_i32(w);
        if (lane == 0) {
            smem[0] = w;
        }
    }
    __syncthreads();
    int32_t res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int32_t block_reduce_min_i32(int32_t val, int32_t* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_min_i32(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        int32_t w = (lane < num_warps) ? smem[lane] : 0x7FFFFFFF;
        w = warp_reduce_min_i32(w);
        if (lane == 0) {
            smem[0] = w;
        }
    }
    __syncthreads();
    int32_t res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ ArgmaxPair block_reduce_argmax(
    ArgmaxPair val, float* smem_val, int32_t* smem_idx) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_argmax(val);
    if (lane == 0) {
        smem_val[wid] = val.val;
        smem_idx[wid] = val.idx;
    }
    __syncthreads();

    if (wid == 0) {
        ArgmaxPair w = (lane < num_warps) ? ArgmaxPair{smem_val[lane], smem_idx[lane]}
                                          : ArgmaxPair{-INFINITY, 0x7FFFFFFF};
        w = warp_reduce_argmax(w);
        if (lane == 0) {
            smem_val[0] = w.val;
            smem_idx[0] = w.idx;
        }
    }
    __syncthreads();
    ArgmaxPair res = {smem_val[0], smem_idx[0]};
    __syncthreads();
    return res;
}

template <typename T>
__device__ __forceinline__ float block_online_lse(
    const T* logits, int32_t vocab_size, float inv_temp, float* smem_m, float* smem_d) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    OnlinePair local = {-INFINITY, 0.0f};

    if constexpr (sizeof(T) == 4) {
        if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
            int32_t vec_n = vocab_size >> 2;
            const float4* vptr = reinterpret_cast<const float4*>(logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                float4 f = vptr[i];
                float arr[4] = {f.x, f.y, f.z, f.w};
                for (int j = 0; j < 4; ++j) {
                    if (!is_neg_inf(arr[j])) {
                        online_push(local, arr[j] * inv_temp);
                    }
                }
            }
            for (int32_t v = (vec_n << 2) + tid; v < vocab_size; v += stride) {
                float val = to_float(logits[v]);
                if (!is_neg_inf(val)) {
                    online_push(local, val * inv_temp);
                }
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                float val = to_float(logits[v]);
                if (!is_neg_inf(val)) {
                    online_push(local, val * inv_temp);
                }
            }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
            int32_t vec_n = vocab_size >> 3;
            const uint4* vptr = reinterpret_cast<const uint4*>(logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                uint4 raw = vptr[i];
                const T* arr = reinterpret_cast<const T*>(&raw);
                for (int j = 0; j < 8; ++j) {
                    float val = to_float(arr[j]);
                    if (!is_neg_inf(val)) {
                        online_push(local, val * inv_temp);
                    }
                }
            }
            for (int32_t v = (vec_n << 3) + tid; v < vocab_size; v += stride) {
                float val = to_float(logits[v]);
                if (!is_neg_inf(val)) {
                    online_push(local, val * inv_temp);
                }
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                float val = to_float(logits[v]);
                if (!is_neg_inf(val)) {
                    online_push(local, val * inv_temp);
                }
            }
        }
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    local = warp_reduce_online(local);
    if (lane == 0) {
        smem_m[wid] = local.m;
        smem_d[wid] = local.d;
    }
    __syncthreads();

    if (wid == 0) {
        OnlinePair w = (lane < num_warps) ? OnlinePair{smem_m[lane], smem_d[lane]}
                                          : OnlinePair{-INFINITY, 0.0f};
        w = warp_reduce_online(w);
        if (lane == 0) {
            smem_m[0] = w.m;
            smem_d[0] = w.d;
        }
    }
    __syncthreads();
    float m = smem_m[0];
    float d = smem_d[0];
    __syncthreads();
    return is_neg_inf(m) ? -INFINITY : (m + logf(d));
}

template <typename T>
__device__ __forceinline__ void block_online_lse_pair(
    const T* p_logits,
    const T* q_logits,
    int32_t vocab_size,
    float inv_temp,
    float* smem_m,
    float* smem_d,
    float* out_lse_p,
    float* out_lse_q) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    OnlinePair lp = {-INFINITY, 0.0f};
    OnlinePair lq = {-INFINITY, 0.0f};

    bool aligned = ((reinterpret_cast<uintptr_t>(p_logits) & 15u) == 0) &&
                   ((reinterpret_cast<uintptr_t>(q_logits) & 15u) == 0);

    if constexpr (sizeof(T) == 4) {
        if (aligned) {
            int32_t vec_n = vocab_size >> 2;
            const float4* vp = reinterpret_cast<const float4*>(p_logits);
            const float4* vq = reinterpret_cast<const float4*>(q_logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                float4 fp = vp[i];
                float4 fq = vq[i];
                float ap[4] = {fp.x, fp.y, fp.z, fp.w};
                float aq[4] = {fq.x, fq.y, fq.z, fq.w};
                for (int j = 0; j < 4; ++j) {
                    if (!is_neg_inf(ap[j])) {
                        online_push(lp, ap[j] * inv_temp);
                    }
                    if (!is_neg_inf(aq[j])) {
                        online_push(lq, aq[j] * inv_temp);
                    }
                }
            }
            for (int32_t v = (vec_n << 2) + tid; v < vocab_size; v += stride) {
                float vp_s = to_float(p_logits[v]);
                float vq_s = to_float(q_logits[v]);
                if (!is_neg_inf(vp_s)) {
                    online_push(lp, vp_s * inv_temp);
                }
                if (!is_neg_inf(vq_s)) {
                    online_push(lq, vq_s * inv_temp);
                }
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                float vp_s = to_float(p_logits[v]);
                float vq_s = to_float(q_logits[v]);
                if (!is_neg_inf(vp_s)) {
                    online_push(lp, vp_s * inv_temp);
                }
                if (!is_neg_inf(vq_s)) {
                    online_push(lq, vq_s * inv_temp);
                }
            }
        }
    } else {
        if (aligned) {
            int32_t vec_n = vocab_size >> 3;
            const uint4* vp = reinterpret_cast<const uint4*>(p_logits);
            const uint4* vq = reinterpret_cast<const uint4*>(q_logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                uint4 rp = vp[i];
                uint4 rq = vq[i];
                const T* ap = reinterpret_cast<const T*>(&rp);
                const T* aq = reinterpret_cast<const T*>(&rq);
                for (int j = 0; j < 8; ++j) {
                    float fp = to_float(ap[j]);
                    float fq = to_float(aq[j]);
                    if (!is_neg_inf(fp)) {
                        online_push(lp, fp * inv_temp);
                    }
                    if (!is_neg_inf(fq)) {
                        online_push(lq, fq * inv_temp);
                    }
                }
            }
            for (int32_t v = (vec_n << 3) + tid; v < vocab_size; v += stride) {
                float vp_s = to_float(p_logits[v]);
                float vq_s = to_float(q_logits[v]);
                if (!is_neg_inf(vp_s)) {
                    online_push(lp, vp_s * inv_temp);
                }
                if (!is_neg_inf(vq_s)) {
                    online_push(lq, vq_s * inv_temp);
                }
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                float vp_s = to_float(p_logits[v]);
                float vq_s = to_float(q_logits[v]);
                if (!is_neg_inf(vp_s)) {
                    online_push(lp, vp_s * inv_temp);
                }
                if (!is_neg_inf(vq_s)) {
                    online_push(lq, vq_s * inv_temp);
                }
            }
        }
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    lp = warp_reduce_online(lp);
    lq = warp_reduce_online(lq);
    if (lane == 0) {
        smem_m[wid] = lp.m;
        smem_d[wid] = lp.d;
        smem_m[32 + wid] = lq.m;
        smem_d[32 + wid] = lq.d;
    }
    __syncthreads();

    if (wid == 0) {
        OnlinePair wp = (lane < num_warps) ? OnlinePair{smem_m[lane], smem_d[lane]}
                                           : OnlinePair{-INFINITY, 0.0f};
        OnlinePair wq = (lane < num_warps) ? OnlinePair{smem_m[32 + lane], smem_d[32 + lane]}
                                           : OnlinePair{-INFINITY, 0.0f};
        wp = warp_reduce_online(wp);
        wq = warp_reduce_online(wq);
        if (lane == 0) {
            smem_m[0] = wp.m;
            smem_d[0] = wp.d;
            smem_m[32] = wq.m;
            smem_d[32] = wq.d;
        }
    }
    __syncthreads();
    float mp = smem_m[0];
    float dp = smem_d[0];
    float mq = smem_m[32];
    float dq = smem_d[32];
    __syncthreads();
    *out_lse_p = is_neg_inf(mp) ? -INFINITY : (mp + logf(dp));
    *out_lse_q = is_neg_inf(mq) ? -INFINITY : (mq + logf(dq));
}

template <typename T>
__device__ __forceinline__ int32_t block_argmax_logits(
    const T* logits, int32_t vocab_size, float* smem_val, int32_t* smem_idx) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    ArgmaxPair local = {-INFINITY, 0x7FFFFFFF};

    if constexpr (sizeof(T) == 4) {
        if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
            int32_t vec_n = vocab_size >> 2;
            const float4* vptr = reinterpret_cast<const float4*>(logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                float4 f = vptr[i];
                int32_t base = i << 2;
                float arr[4] = {f.x, f.y, f.z, f.w};
                for (int j = 0; j < 4; ++j) {
                    local = combine_argmax(local, {arr[j], base + j});
                }
            }
            for (int32_t v = (vec_n << 2) + tid; v < vocab_size; v += stride) {
                local = combine_argmax(local, {to_float(logits[v]), v});
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                local = combine_argmax(local, {to_float(logits[v]), v});
            }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
            int32_t vec_n = vocab_size >> 3;
            const uint4* vptr = reinterpret_cast<const uint4*>(logits);
            for (int32_t i = tid; i < vec_n; i += stride) {
                uint4 raw = vptr[i];
                const T* arr = reinterpret_cast<const T*>(&raw);
                int32_t base = i << 3;
                for (int j = 0; j < 8; ++j) {
                    local = combine_argmax(local, {to_float(arr[j]), base + j});
                }
            }
            for (int32_t v = (vec_n << 3) + tid; v < vocab_size; v += stride) {
                local = combine_argmax(local, {to_float(logits[v]), v});
            }
        } else {
            for (int32_t v = tid; v < vocab_size; v += stride) {
                local = combine_argmax(local, {to_float(logits[v]), v});
            }
        }
    }

    ArgmaxPair best = block_reduce_argmax(local, smem_val, smem_idx);
    return best.idx < vocab_size ? best.idx : 0;
}

__device__ __forceinline__ float warp_inclusive_scan(float val) {
    int lane = threadIdx.x & 31;
    for (int offset = 1; offset < 32; offset <<= 1) {
        float n = __shfl_up_sync(0xFFFFFFFFu, val, offset);
        if (lane >= offset) {
            val += n;
        }
    }
    return val;
}

struct BlockPrefixScanSmem {
    float tile_sums[512];
    float warp_totals[32];
    float warp_prefixes[32];
    int32_t int_buf[32];
    float total_z;
    float win_tile_excl;
    int32_t win_tile;
    int32_t last_pos;
    int32_t result;
};

template <typename T, bool Residual>
__device__ __forceinline__ int32_t block_sample_inverse_cdf(
    const T* p_logits,
    const T* q_logits,
    int32_t vocab_size,
    float inv_temp,
    float lse_p,
    float lse_q,
    float u,
    BlockPrefixScanSmem* smem,
    float* out_z = nullptr) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    constexpr int32_t kVec = (sizeof(T) == 4) ? 4 : 8;
    int32_t base_tile = blockDim.x * kVec;
    int32_t steps_per_tile = 1;
    if (vocab_size > base_tile * 512) {
        steps_per_tile = (vocab_size + base_tile * 512 - 1) / (base_tile * 512);
    }
    int32_t tile_elems = base_tile * steps_per_tile;
    int32_t num_tiles = (vocab_size + tile_elems - 1) / tile_elems;

    bool aligned = ((reinterpret_cast<uintptr_t>(p_logits) & 15u) == 0);
    if constexpr (Residual) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(q_logits) & 15u) == 0);
    }

    int32_t local_last = -1;
    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t t_start = t * tile_elems;
        int32_t t_end = t_start + tile_elems;
        if (t_end > vocab_size) {
            t_end = vocab_size;
        }
        float t_local = 0.0f;

        if (aligned) {
            for (int32_t v_base = t_start + tid * kVec; v_base < t_end; v_base += base_tile) {
                if (v_base + kVec <= t_end) {
                    if constexpr (sizeof(T) == 4) {
                        float4 fp = *reinterpret_cast<const float4*>(p_logits + v_base);
                        float ap[4] = {fp.x, fp.y, fp.z, fp.w};
                        float aq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if constexpr (Residual) {
                            float4 fq = *reinterpret_cast<const float4*>(q_logits + v_base);
                            aq[0] = fq.x;
                            aq[1] = fq.y;
                            aq[2] = fq.z;
                            aq[3] = fq.w;
                        }
                        for (int j = 0; j < 4; ++j) {
                            float pv = is_neg_inf(ap[j]) ? 0.0f : expf(ap[j] * inv_temp - lse_p);
                            float w = pv;
                            if constexpr (Residual) {
                                float qv = is_neg_inf(aq[j]) ? 0.0f : expf(aq[j] * inv_temp - lse_q);
                                w = pv - qv;
                            }
                            if (w > 0.0f) {
                                t_local += w;
                                local_last = v_base + j;
                            }
                        }
                    } else {
                        uint4 rp = *reinterpret_cast<const uint4*>(p_logits + v_base);
                        const T* ap = reinterpret_cast<const T*>(&rp);
                        uint4 rq{};
                        const T* aq = nullptr;
                        if constexpr (Residual) {
                            rq = *reinterpret_cast<const uint4*>(q_logits + v_base);
                            aq = reinterpret_cast<const T*>(&rq);
                        }
                        for (int j = 0; j < 8; ++j) {
                            float lp = to_float(ap[j]);
                            float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
                            float w = pv;
                            if constexpr (Residual) {
                                float lq = to_float(aq[j]);
                                float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                                w = pv - qv;
                            }
                            if (w > 0.0f) {
                                t_local += w;
                                local_last = v_base + j;
                            }
                        }
                    }
                } else {
                    for (int32_t v = v_base; v < t_end; ++v) {
                        float lp = to_float(p_logits[v]);
                        float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
                        float w = pv;
                        if constexpr (Residual) {
                            float lq = to_float(q_logits[v]);
                            float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                            w = pv - qv;
                        }
                        if (w > 0.0f) {
                            t_local += w;
                            local_last = v;
                        }
                    }
                }
            }
        } else {
            for (int32_t v = t_start + tid; v < t_end; v += blockDim.x) {
                float lp = to_float(p_logits[v]);
                float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
                float w = pv;
                if constexpr (Residual) {
                    float lq = to_float(q_logits[v]);
                    float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                    w = pv - qv;
                }
                if (w > 0.0f) {
                    t_local += w;
                    if (v > local_last) {
                        local_last = v;
                    }
                }
            }
        }

        float tile_sum = block_reduce_sum(t_local, smem->warp_totals);
        if (tid == 0) {
            smem->tile_sums[t] = tile_sum;
        }
    }

    int32_t last_pos = block_reduce_max_i32(local_last, smem->int_buf);
    if (tid == 0) {
        float total_z = 0.0f;
        for (int32_t t = 0; t < num_tiles; ++t) {
            total_z += smem->tile_sums[t];
        }
        smem->total_z = total_z;
        smem->last_pos = last_pos;
        if (out_z) {
            *out_z = total_z;
        }
        float thresh = u * total_z;
        int32_t win_t = num_tiles - 1;
        float win_excl = 0.0f;
        float acc = 0.0f;
        for (int32_t t = 0; t < num_tiles; ++t) {
            float ts = smem->tile_sums[t];
            if (acc + ts > thresh) {
                win_t = t;
                win_excl = acc;
                break;
            }
            acc += ts;
            if (t == num_tiles - 1) {
                win_excl = acc - ts;
            }
        }
        smem->win_tile = win_t;
        smem->win_tile_excl = win_excl;
        smem->result = last_pos;
    }
    __syncthreads();

    float total_z = smem->total_z;
    if (total_z <= 0.0f || smem->last_pos < 0) {
        return -1;
    }

    float thresh = u * total_z;
    int32_t win_t = smem->win_tile;
    float base_excl = smem->win_tile_excl;
    int32_t wt_start = win_t * tile_elems;
    int32_t wt_end = wt_start + tile_elems;
    if (wt_end > vocab_size) {
        wt_end = vocab_size;
    }

    for (int32_t s = 0; s < steps_per_tile; ++s) {
        int32_t sub_start = wt_start + s * base_tile;
        if (sub_start >= wt_end) {
            break;
        }
        int32_t sub_end = sub_start + base_tile;
        if (sub_end > wt_end) {
            sub_end = wt_end;
        }

        float w_reg[kVec];
        float local_sum = 0.0f;
        int32_t s_last = -1;
        int32_t v_base = sub_start + tid * kVec;

        if (aligned && v_base + kVec <= sub_end) {
            if constexpr (sizeof(T) == 4) {
                float4 fp = *reinterpret_cast<const float4*>(p_logits + v_base);
                float ap[4] = {fp.x, fp.y, fp.z, fp.w};
                float aq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (Residual) {
                    float4 fq = *reinterpret_cast<const float4*>(q_logits + v_base);
                    aq[0] = fq.x;
                    aq[1] = fq.y;
                    aq[2] = fq.z;
                    aq[3] = fq.w;
                }
                for (int j = 0; j < 4; ++j) {
                    float pv = is_neg_inf(ap[j]) ? 0.0f : expf(ap[j] * inv_temp - lse_p);
                    float w = pv;
                    if constexpr (Residual) {
                        float qv = is_neg_inf(aq[j]) ? 0.0f : expf(aq[j] * inv_temp - lse_q);
                        w = pv - qv;
                    }
                    w = (w > 0.0f) ? w : 0.0f;
                    w_reg[j] = w;
                    if (w > 0.0f) {
                        local_sum += w;
                        s_last = v_base + j;
                    }
                }
            } else {
                uint4 rp = *reinterpret_cast<const uint4*>(p_logits + v_base);
                const T* ap = reinterpret_cast<const T*>(&rp);
                uint4 rq{};
                const T* aq = nullptr;
                if constexpr (Residual) {
                    rq = *reinterpret_cast<const uint4*>(q_logits + v_base);
                    aq = reinterpret_cast<const T*>(&rq);
                }
                for (int j = 0; j < 8; ++j) {
                    float lp = to_float(ap[j]);
                    float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
                    float w = pv;
                    if constexpr (Residual) {
                        float lq = to_float(aq[j]);
                        float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                        w = pv - qv;
                    }
                    w = (w > 0.0f) ? w : 0.0f;
                    w_reg[j] = w;
                    if (w > 0.0f) {
                        local_sum += w;
                        s_last = v_base + j;
                    }
                }
            }
        } else {
            for (int j = 0; j < kVec; ++j) {
                int32_t v = v_base + j;
                float w = 0.0f;
                if (v < sub_end) {
                    float lp = to_float(p_logits[v]);
                    float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
                    w = pv;
                    if constexpr (Residual) {
                        float lq = to_float(q_logits[v]);
                        float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
                        w = pv - qv;
                    }
                    w = (w > 0.0f) ? w : 0.0f;
                    if (w > 0.0f) {
                        local_sum += w;
                        s_last = v;
                    }
                }
                w_reg[j] = w;
            }
        }

        float warp_incl = warp_inclusive_scan(local_sum);
        if (lane == 31) {
            smem->warp_totals[wid] = warp_incl;
        }
        __syncthreads();

        if (wid == 0) {
            float wt = (lane < num_warps) ? smem->warp_totals[lane] : 0.0f;
            float wp_incl = warp_inclusive_scan(wt);
            if (lane < num_warps) {
                smem->warp_prefixes[lane] = wp_incl - wt;
            }
            if (lane == 31) {
                smem->warp_totals[31] = wp_incl;
            }
        }
        __syncthreads();

        float thread_excl = base_excl + smem->warp_prefixes[wid] + (warp_incl - local_sum);
        float thread_incl = base_excl + smem->warp_prefixes[wid] + warp_incl;
        bool hit = (s_last >= 0) && (thread_incl > thresh);
        int32_t win_tid = block_reduce_min_i32(hit ? tid : blockDim.x, smem->int_buf);

        if (win_tid < blockDim.x) {
            if (tid == win_tid) {
                float cdf = thread_excl;
                int32_t picked = s_last;
                for (int j = 0; j < kVec; ++j) {
                    if (w_reg[j] > 0.0f) {
                        cdf += w_reg[j];
                        if (cdf > thresh) {
                            picked = v_base + j;
                            break;
                        }
                    }
                }
                smem->result = picked;
            }
            __syncthreads();
            return smem->result;
        }
        base_excl += smem->warp_totals[31];
        __syncthreads();
    }

    return smem->result;
}

template <typename T, bool Residual>
__device__ __forceinline__ int32_t block_sample_gumbel_max(
    const T* p_logits,
    const T* q_logits,
    int32_t vocab_size,
    float inv_temp,
    float lse_p,
    float lse_q,
    const RngConfig& rng,
    uint64_t global_row,
    int32_t pos,
    float* smem_val,
    int32_t* smem_idx) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    ArgmaxPair local = {-INFINITY, 0x7FFFFFFF};

    for (int32_t v = tid; v < vocab_size; v += stride) {
        float lp = to_float(p_logits[v]);
        float pv = is_neg_inf(lp) ? 0.0f : expf(lp * inv_temp - lse_p);
        float w = pv;
        if constexpr (Residual) {
            float lq = to_float(q_logits[v]);
            float qv = is_neg_inf(lq) ? 0.0f : expf(lq * inv_temp - lse_q);
            w = pv - qv;
        }
        if (w > 0.0f) {
            float u_open = philox_gumbel_u23_open(rng, global_row, pos, v);
            float g = -logf(-logf(u_open));
            float score = logf(w) + g;
            local = combine_argmax(local, {score, v});
        }
    }
    ArgmaxPair best = block_reduce_argmax(local, smem_val, smem_idx);
    return best.idx < vocab_size ? best.idx : -1;
}

}
