#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "specverify/specverify.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        EXPECT_EQ(err_, cudaSuccess) << cudaGetErrorString(err_);               \
    } while (0)

namespace {

constexpr specverify::KernelVariant kAllGpuExactVariants[] = {
    specverify::KernelVariant::FusedOneLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerPos,
    specverify::KernelVariant::FusedOneLaunchBlockPerPos,
    specverify::KernelVariant::UnfusedGpu,
    specverify::KernelVariant::FusedSharedMemReduce,
    specverify::KernelVariant::NaivePilot
};

constexpr specverify::KernelVariant kAllDtypeVariants[] = {
    specverify::KernelVariant::FusedOneLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerPos,
    specverify::KernelVariant::FusedOneLaunchBlockPerPos,
    specverify::KernelVariant::UnfusedGpu,
    specverify::KernelVariant::FusedSharedMemReduce
};

struct VerifyRunResult {
    std::vector<int32_t> counts;
    std::vector<int32_t> next_tokens;
};

VerifyRunResult run_variant_f32(
    specverify::KernelVariant variant,
    const std::vector<float>& target,
    const std::vector<float>& draft,
    const std::vector<int32_t>& tokens,
    int32_t num_ctx,
    int32_t b,
    int32_t k,
    int32_t v,
    float temp,
    const std::vector<float>* ext_a = nullptr,
    const std::vector<float>* ext_r = nullptr,
    int32_t tpb = 256) {
    VerifyRunResult res{std::vector<int32_t>(b, -1), std::vector<int32_t>(b, -1)};
    specverify::VerifyParams p{};
    p.dtype = specverify::DType::F32;
    p.num_contexts = num_ctx;
    p.batch_size = b;
    p.draft_len = k;
    p.vocab_size = v;
    p.temperature = temp;
    p.variant = variant;
    p.launch.threads_per_block = tpb;
    p.rng.seed = 12345;

    if (variant == specverify::KernelVariant::HostSequentialCpp) {
        p.target_logits = target.data();
        p.draft_logits = draft.data();
        p.draft_tokens = tokens.data();
        p.external_accept_u = ext_a ? ext_a->data() : nullptr;
        p.external_resample_u = ext_r ? ext_r->data() : nullptr;
        specverify::VerifyOutputs out{res.counts.data(), res.next_tokens.data()};
        EXPECT_EQ(specverify::verify(p, out), specverify::Status::Ok);
        return res;
    }

    float* d_p = nullptr;
    float* d_q = nullptr;
    int32_t* d_tok = nullptr;
    float* d_ea = nullptr;
    float* d_er = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_next = nullptr;
    void* d_ws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_p, target.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, draft.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, tokens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_p, target.data(), target.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, draft.data(), draft.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, tokens.data(), tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (ext_a) {
        CUDA_CHECK(cudaMalloc(&d_ea, ext_a->size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ea, ext_a->data(), ext_a->size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (ext_r) {
        CUDA_CHECK(cudaMalloc(&d_er, ext_r->size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_er, ext_r->data(), ext_r->size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    size_t ws_bytes = specverify::verify_workspace_bytes(p);
    if (ws_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    }

    p.target_logits = d_p;
    p.draft_logits = d_q;
    p.draft_tokens = d_tok;
    p.external_accept_u = d_ea;
    p.external_resample_u = d_er;
    p.workspace = d_ws;
    p.workspace_size = ws_bytes;

    specverify::VerifyOutputs out{d_cnt, d_next};
    EXPECT_EQ(specverify::verify(p, out), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(res.counts.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.next_tokens.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_next));
    if (d_ea) {
        CUDA_CHECK(cudaFree(d_ea));
    }
    if (d_er) {
        CUDA_CHECK(cudaFree(d_er));
    }
    if (d_ws) {
        CUDA_CHECK(cudaFree(d_ws));
    }
    return res;
}

TEST(EdgeCasesTest, PEqualsQAndZeroResidualFallback) {
    constexpr int32_t v = 16;
    std::vector<float> p(2 * v, -10.0f);
    p[3] = 5.0f;
    p[v + 7] = 5.0f;
    std::vector<float> q(p.begin(), p.begin() + v);
    std::vector<int32_t> tok = {3};

    for (auto var : kAllGpuExactVariants) {
        auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f);
        EXPECT_EQ(r.counts[0], 1);
        EXPECT_EQ(r.next_tokens[0], 7);
    }

    // Force rejection with p == q everywhere else by drafting a -inf token at idx 0
    float ninf = -std::numeric_limits<float>::infinity();
    p[0] = ninf;
    q[0] = ninf;
    p[3] = 10.0f;
    q[3] = 10.0f;
    tok[0] = 0;
    for (auto var : kAllGpuExactVariants) {
        auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f);
        EXPECT_EQ(r.counts[0], 0);
        // Must fall back to p_0 (concentrated on token 3), never V - 1
        EXPECT_EQ(r.next_tokens[0], 3);
    }
}

TEST(EdgeCasesTest, NearlyZeroResidualMass) {
    constexpr int32_t v = 8;
    std::vector<float> p(2 * v, 0.0f);
    std::vector<float> q(v, 0.0f);
    p[2] = 1.0e-7f;
    std::vector<int32_t> tok = {0};
    std::vector<float> ext_a = {0.9999999f};
    std::vector<float> ext_r = {0.5f};

    auto h = run_variant_f32(specverify::KernelVariant::HostSequentialCpp, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a, &ext_r);
    for (auto var : kAllGpuExactVariants) {
        auto g = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a, &ext_r);
        EXPECT_EQ(g.counts[0], h.counts[0]);
        EXPECT_EQ(g.next_tokens[0], h.next_tokens[0]);
    }
}

TEST(EdgeCasesTest, InfAndMaskedLogitsRules) {
    float ninf = -std::numeric_limits<float>::infinity();
    constexpr int32_t v = 8;

    // Case 1: q(x) == 0 (-inf), p(x) > 0 -> always accept even if u = 1 - 2^-24
    {
        std::vector<float> p(2 * v, ninf);
        std::vector<float> q(v, ninf);
        p[2] = 0.0f;
        p[v + 5] = 0.0f;
        q[4] = 0.0f;
        std::vector<int32_t> tok = {2};
        std::vector<float> ext_a = {1.0f - specverify::kUniformScale24};
        for (auto var : kAllGpuExactVariants) {
            auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a);
            EXPECT_EQ(r.counts[0], 1);
            EXPECT_EQ(r.next_tokens[0], 5);
        }
    }

    // Case 2: p(x) == 0 (-inf) -> always reject even if u == 0.0f and q(x) == 0 (-inf)
    {
        std::vector<float> p(2 * v, ninf);
        std::vector<float> q(v, ninf);
        p[3] = 0.0f;
        q[4] = 0.0f;
        std::vector<int32_t> tok = {1};
        std::vector<float> ext_a = {0.0f};
        for (auto var : kAllGpuExactVariants) {
            auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a);
            EXPECT_EQ(r.counts[0], 0);
            EXPECT_EQ(r.next_tokens[0], 3);
        }
    }
}

TEST(EdgeCasesTest, UniformBoundaryValuesZeroAndMax) {
    float ninf = -std::numeric_limits<float>::infinity();
    constexpr int32_t v = 10;
    std::vector<float> p(2 * v, ninf);
    std::vector<float> q(v, ninf);
    // Positive residual only on tokens 3 and 7 (leading 0..2 and trailing 8..9 are zero weight)
    p[3] = 1.0f;
    p[7] = 1.0f;
    q[0] = 0.0f;
    std::vector<int32_t> tok = {0};
    std::vector<float> ext_a = {0.5f};

    std::vector<float> ext_r_zero = {0.0f};
    std::vector<float> ext_r_max = {1.0f - specverify::kUniformScale24};

    for (auto var : kAllGpuExactVariants) {
        auto r0 = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a, &ext_r_zero);
        EXPECT_EQ(r0.counts[0], 0);
        EXPECT_EQ(r0.next_tokens[0], 3);

        auto r1 = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a, &ext_r_max);
        EXPECT_EQ(r1.counts[0], 0);
        EXPECT_EQ(r1.next_tokens[0], 7);
    }
}

TEST(EdgeCasesTest, GreedyLowestIndexTieBreak) {
    constexpr int32_t v = 8;
    std::vector<float> p(2 * v, 1.0f);
    std::vector<float> q(v, 0.0f);
    p[2] = 5.0f;
    p[5] = 5.0f;
    std::vector<int32_t> tok = {5};

    for (auto var : kAllGpuExactVariants) {
        auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 0.0f);
        EXPECT_EQ(r.counts[0], 0);
        EXPECT_EQ(r.next_tokens[0], 2);
    }
}

TEST(EdgeCasesTest, ArbitraryVocabSizesNonWarpMultiple) {
    const int32_t vocabs[] = {1, 31, 33, 257, 4099, 49152};
    for (int32_t v : vocabs) {
        std::vector<float> p(2 * v, -5.0f);
        std::vector<float> q(v, -5.0f);
        int32_t target_tok = (v > 1) ? (v - 1) : 0;
        p[target_tok] = 4.0f;
        std::vector<int32_t> tok = {0};
        std::vector<float> ext_a = {0.99f};
        std::vector<float> ext_r = {0.5f};

        for (auto var : kAllGpuExactVariants) {
            auto r = run_variant_f32(var, p, q, tok, 1, 1, 1, v, 1.0f, &ext_a, &ext_r);
            if (v == 1) {
                EXPECT_EQ(r.counts[0], 1);
                EXPECT_EQ(r.next_tokens[0], 0);
            } else {
                EXPECT_EQ(r.counts[0], 0);
                EXPECT_EQ(r.next_tokens[0], target_tok);
            }
        }
    }
}

TEST(EdgeCasesTest, F16AndBf16Support) {
    constexpr int32_t b = 2;
    constexpr int32_t k = 2;
    constexpr int32_t v = 35;

    std::vector<__half> hp(b * (k + 1) * v, __float2half(-4.0f));
    std::vector<__half> hq(b * k * v, __float2half(-4.0f));
    hp[(0 * 3 + 0) * v + 3] = __float2half(4.0f);
    hp[(0 * 3 + 1) * v + 4] = __float2half(4.0f);
    hp[(0 * 3 + 2) * v + 5] = __float2half(4.0f);
    hp[(1 * 3 + 0) * v + 10] = __float2half(4.0f);

    std::vector<__nv_bfloat16> bp(b * (k + 1) * v, __float2bfloat16(-4.0f));
    std::vector<__nv_bfloat16> bq(b * k * v, __float2bfloat16(-4.0f));
    bp[(0 * 3 + 0) * v + 3] = __float2bfloat16(4.0f);
    bp[(0 * 3 + 1) * v + 4] = __float2bfloat16(4.0f);
    bp[(0 * 3 + 2) * v + 5] = __float2bfloat16(4.0f);
    bp[(1 * 3 + 0) * v + 10] = __float2bfloat16(4.0f);

    std::vector<int32_t> tok = {3, 4, 0, 0};

    for (int dt_i = 0; dt_i < 2; ++dt_i) {
        specverify::DType dt = (dt_i == 0) ? specverify::DType::F16 : specverify::DType::BF16;
        void* d_p = nullptr;
        void* d_q = nullptr;
        int32_t* d_tok = nullptr;
        int32_t* d_cnt = nullptr;
        int32_t* d_next = nullptr;
        size_t p_bytes = hp.size() * 2;
        size_t q_bytes = hq.size() * 2;
        CUDA_CHECK(cudaMalloc(&d_p, p_bytes));
        CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
        CUDA_CHECK(cudaMalloc(&d_tok, tok.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_p, dt_i == 0 ? (void*)hp.data() : (void*)bp.data(), p_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, dt_i == 0 ? (void*)hq.data() : (void*)bq.data(), q_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (auto var : kAllDtypeVariants) {
            specverify::VerifyParams p{};
            p.target_logits = d_p;
            p.draft_logits = d_q;
            p.draft_tokens = d_tok;
            p.dtype = dt;
            p.num_contexts = b;
            p.batch_size = b;
            p.draft_len = k;
            p.vocab_size = v;
            p.temperature = 0.0f;
            p.variant = var;
            size_t ws = specverify::verify_workspace_bytes(p);
            void* d_ws = nullptr;
            if (ws > 0) {
                CUDA_CHECK(cudaMalloc(&d_ws, ws));
            }
            p.workspace = d_ws;
            p.workspace_size = ws;

            specverify::VerifyOutputs out{d_cnt, d_next};
            ASSERT_EQ(specverify::verify(p, out), specverify::Status::Ok);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> hc(b), hn(b);
            CUDA_CHECK(cudaMemcpy(hc.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hn.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (d_ws) {
                CUDA_CHECK(cudaFree(d_ws));
            }
            EXPECT_EQ(hc[0], 2);
            EXPECT_EQ(hn[0], 5);
            EXPECT_EQ(hc[1], 0);
            EXPECT_EQ(hn[1], 10);
        }

        CUDA_CHECK(cudaFree(d_p));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_tok));
        CUDA_CHECK(cudaFree(d_cnt));
        CUDA_CHECK(cudaFree(d_next));
    }
}

}
