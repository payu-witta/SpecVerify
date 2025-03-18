#include "specverify/specverify.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "philox.cuh"

namespace specverify {

namespace {

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float load_logit_host(const void* base, size_t idx, DType dtype) {
    if (dtype == DType::F32) {
        return static_cast<const float*>(base)[idx];
    }
    uint16_t raw = static_cast<const uint16_t*>(base)[idx];
    return dtype == DType::F16 ? f16_to_f32(raw) : bf16_to_f32(raw);
}

inline float host_compute_lse(const void* base, size_t offset, int32_t vocab_size, DType dtype, float inv_temp) {
    float max_val = -std::numeric_limits<float>::infinity();
    for (int32_t v = 0; v < vocab_size; ++v) {
        float val = load_logit_host(base, offset + v, dtype);
        if (!std::isfinite(val) && val < 0.0f) {
            continue;
        }
        float scaled = val * inv_temp;
        if (scaled > max_val) {
            max_val = scaled;
        }
    }
    if (!std::isfinite(max_val)) {
        return -std::numeric_limits<float>::infinity();
    }
    float sum_exp = 0.0f;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float val = load_logit_host(base, offset + v, dtype);
        if (!std::isfinite(val) && val < 0.0f) {
            continue;
        }
        sum_exp += std::exp(val * inv_temp - max_val);
    }
    return max_val + std::log(sum_exp);
}

inline int32_t host_argmax(const void* base, size_t offset, int32_t vocab_size, DType dtype) {
    int32_t best = 0;
    float best_val = load_logit_host(base, offset, dtype);
    for (int32_t v = 1; v < vocab_size; ++v) {
        float val = load_logit_host(base, offset + v, dtype);
        if (val > best_val) {
            best_val = val;
            best = v;
        }
    }
    return best;
}

inline float host_logit_prob(float logit, float inv_temp, float lse) {
    if (!std::isfinite(logit) && logit < 0.0f) {
        return 0.0f;
    }
    return std::exp(logit * inv_temp - lse);
}

inline int32_t host_sample_p(
    const void* base, size_t offset, int32_t vocab_size, DType dtype, float inv_temp, float lse_p, float u) {
    float sum_p = 0.0f;
    int32_t last_pos = 0;
    for (int32_t v = 0; v < vocab_size; ++v) {
        float pv = host_logit_prob(load_logit_host(base, offset + v, dtype), inv_temp, lse_p);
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
        float pv = host_logit_prob(load_logit_host(base, offset + v, dtype), inv_temp, lse_p);
        if (pv > 0.0f) {
            cdf += pv;
            if (cdf > thresh) {
                return v;
            }
        }
    }
    return last_pos;
}

}

Status host_sequential_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag) {
    int32_t k = params.draft_len;
    int32_t v_size = params.vocab_size;
    size_t p_stride_ctx = static_cast<size_t>(k + 1) * static_cast<size_t>(v_size);
    size_t q_stride_ctx = static_cast<size_t>(k) * static_cast<size_t>(v_size);

    for (int32_t b = 0; b < params.batch_size; ++b) {
        int32_t ctx = params.row_indices ? params.row_indices[b] : b;
        if (ctx < 0 || ctx >= params.num_contexts) {
            return Status::InvalidArg;
        }
        uint64_t global_row = params.rng.row_offset + static_cast<uint64_t>(b);
        size_t p_ctx_off = static_cast<size_t>(ctx) * p_stride_ctx;
        size_t q_ctx_off = static_cast<size_t>(ctx) * q_stride_ctx;
        const int32_t* d_row = params.draft_tokens + static_cast<size_t>(b) * static_cast<size_t>(k);

        int32_t n = k;
        int32_t greedy_tok = 0;

        if (params.temperature == 0.0f) {
            for (int32_t i = 0; i < k; ++i) {
                size_t p_off = p_ctx_off + static_cast<size_t>(i) * static_cast<size_t>(v_size);
                int32_t best = host_argmax(params.target_logits, p_off, v_size, params.dtype);
                bool ok = (d_row[i] == best);
                if (diag && diag->raw_accept_flags) {
                    diag->raw_accept_flags[static_cast<size_t>(b) * k + i] = ok ? 1 : 0;
                }
                if (diag && diag->accept_probs) {
                    diag->accept_probs[static_cast<size_t>(b) * k + i] = ok ? 1.0f : 0.0f;
                }
                if (!ok) {
                    n = i;
                    greedy_tok = best;
                    break;
                }
            }
            out.accepted_counts[b] = n;
            if (n == k) {
                size_t p_last = p_ctx_off + static_cast<size_t>(k) * static_cast<size_t>(v_size);
                greedy_tok = host_argmax(params.target_logits, p_last, v_size, params.dtype);
            }
            if (diag && diag->residual_mass) {
                diag->residual_mass[b] = 0.0f;
            }
            out.next_tokens[b] = greedy_tok;
            continue;
        }

        float inv_temp = 1.0f / params.temperature;
        float lse_p_n = 0.0f;
        float lse_q_n = 0.0f;
        bool have_lse_n = false;
        for (int32_t i = 0; i < k; ++i) {
            size_t p_off = p_ctx_off + static_cast<size_t>(i) * static_cast<size_t>(v_size);
            size_t q_off = q_ctx_off + static_cast<size_t>(i) * static_cast<size_t>(v_size);
            int32_t x = d_row[i];
            bool ok = false;
            float ap = 0.0f;
            float lse_p = 0.0f;
            float lse_q = 0.0f;
            bool computed_lse = false;

            if (x >= 0 && x < v_size) {
                float lp = load_logit_host(params.target_logits, p_off + x, params.dtype);
                float lq = load_logit_host(params.draft_logits, q_off + x, params.dtype);
                if (!std::isfinite(lp) && lp < 0.0f) {
                    ok = false;
                    ap = 0.0f;
                } else if (!std::isfinite(lq) && lq < 0.0f) {
                    ok = true;
                    ap = 1.0f;
                } else {
                    lse_p = host_compute_lse(params.target_logits, p_off, v_size, params.dtype, inv_temp);
                    lse_q = host_compute_lse(params.draft_logits, q_off, v_size, params.dtype, inv_temp);
                    computed_lse = true;
                    float log_ratio = (lp * inv_temp - lse_p) - (lq * inv_temp - lse_q);
                    ap = (log_ratio >= 0.0f) ? 1.0f : std::exp(log_ratio);
                    float u = params.external_accept_u
                        ? params.external_accept_u[static_cast<size_t>(b) * k + i]
                        : philox_uniform24(params.rng, global_row, i, RngPurpose::AcceptUniform);
                    ok = (log_ratio >= 0.0f || u == 0.0f) ? true : (std::log(u) < log_ratio);
                }
            }
            if (diag && diag->raw_accept_flags) {
                diag->raw_accept_flags[static_cast<size_t>(b) * k + i] = ok ? 1 : 0;
            }
            if (diag && diag->accept_probs) {
                diag->accept_probs[static_cast<size_t>(b) * k + i] = ap;
            }
            if (!ok) {
                n = i;
                lse_p_n = lse_p;
                lse_q_n = lse_q;
                have_lse_n = computed_lse;
                break;
            }
        }

        out.accepted_counts[b] = n;
        float u_res = params.external_resample_u
            ? params.external_resample_u[b]
            : philox_uniform24(params.rng, global_row, n, RngPurpose::ResampleUniform);
        size_t p_off_n = p_ctx_off + static_cast<size_t>(n) * static_cast<size_t>(v_size);

        if (n == k) {
            lse_p_n = host_compute_lse(params.target_logits, p_off_n, v_size, params.dtype, inv_temp);
            if (diag && diag->residual_mass) {
                diag->residual_mass[b] = 1.0f;
            }
            out.next_tokens[b] = host_sample_p(
                params.target_logits, p_off_n, v_size, params.dtype, inv_temp, lse_p_n, u_res);
            continue;
        }

        size_t q_off_n = q_ctx_off + static_cast<size_t>(n) * static_cast<size_t>(v_size);
        if (!have_lse_n) {
            lse_p_n = host_compute_lse(params.target_logits, p_off_n, v_size, params.dtype, inv_temp);
            lse_q_n = host_compute_lse(params.draft_logits, q_off_n, v_size, params.dtype, inv_temp);
        }

        float z = 0.0f;
        int32_t last_pos = 0;
        for (int32_t v = 0; v < v_size; ++v) {
            float pv = host_logit_prob(load_logit_host(params.target_logits, p_off_n + v, params.dtype), inv_temp, lse_p_n);
            float qv = host_logit_prob(load_logit_host(params.draft_logits, q_off_n + v, params.dtype), inv_temp, lse_q_n);
            float w = pv - qv;
            if (w > 0.0f) {
                z += w;
                last_pos = v;
            }
        }
        if (diag && diag->residual_mass) {
            diag->residual_mass[b] = z;
        }
        if (z <= 0.0f) {
            out.next_tokens[b] = host_sample_p(
                params.target_logits, p_off_n, v_size, params.dtype, inv_temp, lse_p_n, u_res);
            continue;
        }
        float thresh = u_res * z;
        float cdf = 0.0f;
        int32_t picked = last_pos;
        for (int32_t v = 0; v < v_size; ++v) {
            float pv = host_logit_prob(load_logit_host(params.target_logits, p_off_n + v, params.dtype), inv_temp, lse_p_n);
            float qv = host_logit_prob(load_logit_host(params.draft_logits, q_off_n + v, params.dtype), inv_temp, lse_q_n);
            float w = pv - qv;
            if (w > 0.0f) {
                cdf += w;
                if (cdf > thresh) {
                    picked = v;
                    break;
                }
            }
        }
        out.next_tokens[b] = picked;
    }
    return Status::Ok;
}

}
