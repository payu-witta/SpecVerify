#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "specverify/specverify.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        ASSERT_EQ(err_, cudaSuccess) << cudaGetErrorString(err_);               \
    } while (0)

namespace {

constexpr specverify::KernelVariant kExactVariants[] = {
    specverify::KernelVariant::FusedOneLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerRow,
    specverify::KernelVariant::FusedTwoLaunchBlockPerPos,
    specverify::KernelVariant::FusedOneLaunchBlockPerPos,
    specverify::KernelVariant::UnfusedGpu,
    specverify::KernelVariant::FusedSharedMemReduce,
    specverify::KernelVariant::NaivePilot
};

void fill_random_problem(
    uint32_t seed, int32_t num_ctx, int32_t b, int32_t k, int32_t v,
    std::vector<float>& p, std::vector<float>& q, std::vector<int32_t>& tok) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.5f);
    std::uniform_int_distribution<int32_t> uid(0, v - 1);
    p.resize(static_cast<size_t>(num_ctx) * (k + 1) * v);
    q.resize(static_cast<size_t>(num_ctx) * k * v);
    tok.resize(static_cast<size_t>(b) * k);
    for (auto& x : p) {
        x = norm(rng);
    }
    for (auto& x : q) {
        x = norm(rng);
    }
    for (auto& x : tok) {
        x = uid(rng);
    }
}

TEST(PropertiesTest, DeterminismAndCrossVariantParity) {
    constexpr int32_t b = 8;
    constexpr int32_t k = 4;
    constexpr int32_t v = 131;
    std::vector<float> p, q;
    std::vector<int32_t> tok;
    fill_random_problem(777, b, b, k, v, p, q, tok);

    std::vector<int32_t> h_cnt(b), h_next(b);
    specverify::VerifyParams hp{};
    hp.target_logits = p.data();
    hp.draft_logits = q.data();
    hp.draft_tokens = tok.data();
    hp.dtype = specverify::DType::F32;
    hp.num_contexts = b;
    hp.batch_size = b;
    hp.draft_len = k;
    hp.vocab_size = v;
    hp.temperature = 0.8f;
    hp.rng = {987654321ull, 3ull, 0ull};
    hp.variant = specverify::KernelVariant::HostSequentialCpp;
    specverify::VerifyOutputs hout{h_cnt.data(), h_next.data()};
    ASSERT_EQ(specverify::verify(hp, hout), specverify::Status::Ok);

    float* d_p = nullptr;
    float* d_q = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, p.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (auto var : kExactVariants) {
        specverify::VerifyParams gp = hp;
        gp.target_logits = d_p;
        gp.draft_logits = d_q;
        gp.draft_tokens = d_tok;
        gp.variant = var;
        size_t ws = specverify::verify_workspace_bytes(gp);
        void* d_ws = nullptr;
        if (ws > 0) {
            CUDA_CHECK(cudaMalloc(&d_ws, ws));
        }
        gp.workspace = d_ws;
        gp.workspace_size = ws;

        specverify::VerifyOutputs gout{d_cnt, d_next};
        ASSERT_EQ(specverify::verify(gp, gout), specverify::Status::Ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> gc1(b), gn1(b);
        CUDA_CHECK(cudaMemcpy(gc1.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gn1.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Repeat call for determinism check
        ASSERT_EQ(specverify::verify(gp, gout), specverify::Status::Ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> gc2(b), gn2(b);
        CUDA_CHECK(cudaMemcpy(gc2.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gn2.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));

        if (d_ws) {
            CUDA_CHECK(cudaFree(d_ws));
        }
        for (int i = 0; i < b; ++i) {
            EXPECT_EQ(gc1[i], gc2[i]);
            EXPECT_EQ(gn1[i], gn2[i]);
            EXPECT_EQ(gc1[i], h_cnt[i]);
            EXPECT_EQ(gn1[i], h_next[i]);
        }
    }

    // GumbelMax support and determinism check
    {
        specverify::VerifyParams gp = hp;
        gp.target_logits = d_p;
        gp.draft_logits = d_q;
        gp.draft_tokens = d_tok;
        gp.variant = specverify::KernelVariant::FusedGumbelMax;
        specverify::VerifyOutputs gout{d_cnt, d_next};
        ASSERT_EQ(specverify::verify(gp, gout), specverify::Status::Ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> gc(b), gn(b);
        CUDA_CHECK(cudaMemcpy(gc.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gn.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < b; ++i) {
            EXPECT_EQ(gc[i], h_cnt[i]);
            EXPECT_GE(gn[i], 0);
            EXPECT_LT(gn[i], v);
        }
    }

    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_next));
}

TEST(PropertiesTest, RowIsolationAndBatchInvariance) {
    constexpr int32_t b = 32;
    constexpr int32_t k = 4;
    constexpr int32_t v = 64;
    std::vector<float> p, q;
    std::vector<int32_t> tok;
    fill_random_problem(2025, b, b, k, v, p, q, tok);

    float* d_p = nullptr;
    float* d_q = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, p.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    specverify::VerifyParams gp{};
    gp.target_logits = d_p;
    gp.draft_logits = d_q;
    gp.draft_tokens = d_tok;
    gp.dtype = specverify::DType::F32;
    gp.num_contexts = b;
    gp.batch_size = b;
    gp.draft_len = k;
    gp.vocab_size = v;
    gp.temperature = 1.0f;
    gp.rng = {555ull, 7ull, 0ull};
    gp.variant = specverify::KernelVariant::FusedOneLaunchBlockPerRow;
    specverify::VerifyOutputs gout{d_cnt, d_next};
    ASSERT_EQ(specverify::verify(gp, gout), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> full_cnt(b), full_next(b);
    CUDA_CHECK(cudaMemcpy(full_cnt.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(full_next.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int32_t row = 0; row < b; row += 7) {
        specverify::VerifyParams sp = gp;
        sp.target_logits = d_p + static_cast<size_t>(row) * (k + 1) * v;
        sp.draft_logits = d_q + static_cast<size_t>(row) * k * v;
        sp.draft_tokens = d_tok + static_cast<size_t>(row) * k;
        sp.num_contexts = 1;
        sp.batch_size = 1;
        sp.rng.row_offset = static_cast<uint64_t>(row);
        int32_t sc = -1, sn = -1;
        specverify::VerifyOutputs sout{d_cnt, d_next};
        ASSERT_EQ(specverify::verify(sp, sout), specverify::Status::Ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&sc, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sn, d_next, sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_EQ(sc, full_cnt[row]);
        EXPECT_EQ(sn, full_next[row]);
    }

    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_next));
}

TEST(PropertiesTest, RowIndicesIndirection1024Trials) {
    constexpr int32_t trials = 1024;
    constexpr int32_t k = 2;
    constexpr int32_t v = 32;
    std::vector<float> p1, q1, p_dup, q_dup;
    std::vector<int32_t> tok1, tok_dup(trials * k);
    fill_random_problem(99, 1, 1, k, v, p1, q1, tok1);

    p_dup.reserve(trials * (k + 1) * v);
    q_dup.reserve(trials * k * v);
    std::vector<int32_t> row_idx(trials, 0);
    for (int i = 0; i < trials; ++i) {
        p_dup.insert(p_dup.end(), p1.begin(), p1.end());
        q_dup.insert(q_dup.end(), q1.begin(), q1.end());
        tok_dup[i * k + 0] = tok1[0];
        tok_dup[i * k + 1] = tok1[1];
    }

    float *d_p1 = nullptr, *d_q1 = nullptr, *d_pdup = nullptr, *d_qdup = nullptr;
    int32_t *d_tok = nullptr, *d_ridx = nullptr, *d_c1 = nullptr, *d_n1 = nullptr, *d_c2 = nullptr, *d_n2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p1, p1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1, q1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pdup, p_dup.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qdup, q_dup.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, tok_dup.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ridx, trials * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_c1, trials * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n1, trials * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_c2, trials * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n2, trials * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_p1, p1.data(), p1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q1, q1.data(), q1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pdup, p_dup.data(), p_dup.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qdup, q_dup.data(), q_dup.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, tok_dup.data(), tok_dup.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ridx, row_idx.data(), trials * sizeof(int32_t), cudaMemcpyHostToDevice));

    specverify::VerifyParams vp1{};
    vp1.target_logits = d_p1;
    vp1.draft_logits = d_q1;
    vp1.draft_tokens = d_tok;
    vp1.row_indices = d_ridx;
    vp1.dtype = specverify::DType::F32;
    vp1.num_contexts = 1;
    vp1.batch_size = trials;
    vp1.draft_len = k;
    vp1.vocab_size = v;
    vp1.temperature = 1.0f;
    vp1.rng = {1234ull, 5ull, 0ull};
    vp1.variant = specverify::KernelVariant::FusedOneLaunchBlockPerRow;
    specverify::VerifyOutputs o1{d_c1, d_n1};
    ASSERT_EQ(specverify::verify(vp1, o1), specverify::Status::Ok);

    specverify::VerifyParams vp2 = vp1;
    vp2.target_logits = d_pdup;
    vp2.draft_logits = d_qdup;
    vp2.row_indices = nullptr;
    vp2.num_contexts = trials;
    specverify::VerifyOutputs o2{d_c2, d_n2};
    ASSERT_EQ(specverify::verify(vp2, o2), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> hc1(trials), hn1(trials), hc2(trials), hn2(trials);
    CUDA_CHECK(cudaMemcpy(hc1.data(), d_c1, trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hn1.data(), d_n1, trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hc2.data(), d_c2, trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hn2.data(), d_n2, trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < trials; ++i) {
        EXPECT_EQ(hc1[i], hc2[i]);
        EXPECT_EQ(hn1[i], hn2[i]);
    }

    CUDA_CHECK(cudaFree(d_p1));
    CUDA_CHECK(cudaFree(d_q1));
    CUDA_CHECK(cudaFree(d_pdup));
    CUDA_CHECK(cudaFree(d_qdup));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_ridx));
    CUDA_CHECK(cudaFree(d_c1));
    CUDA_CHECK(cudaFree(d_n1));
    CUDA_CHECK(cudaFree(d_c2));
    CUDA_CHECK(cudaFree(d_n2));
}

TEST(PropertiesTest, SampleCategoricalMatchesVerifyBonusPath) {
    constexpr int32_t b = 4;
    constexpr int32_t k = 2;
    constexpr int32_t v = 64;
    std::vector<float> p(b * (k + 1) * v, 0.0f);
    std::vector<float> q(b * k * v, 0.0f);
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (auto& x : p) {
        x = norm(rng);
    }
    // Set q == p for positions 0..k-1 so all draft tokens accept (n == k)
    for (int i = 0; i < b; ++i) {
        for (int pos = 0; pos < k; ++pos) {
            for (int j = 0; j < v; ++j) {
                q[(i * k + pos) * v + j] = p[(i * (k + 1) + pos) * v + j];
            }
        }
    }
    std::vector<int32_t> tok(b * k, 0);

    float* d_p = nullptr;
    float* d_q = nullptr;
    float* d_pk = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_next = nullptr;
    int32_t* d_samp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, p.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pk, b * v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_samp, b * sizeof(int32_t)));

    std::vector<float> pk(b * v);
    for (int i = 0; i < b; ++i) {
        for (int j = 0; j < v; ++j) {
            pk[i * v + j] = p[(i * (k + 1) + k) * v + j];
        }
    }
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pk, pk.data(), pk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    specverify::VerifyParams vp{};
    vp.target_logits = d_p;
    vp.draft_logits = d_q;
    vp.draft_tokens = d_tok;
    vp.dtype = specverify::DType::F32;
    vp.num_contexts = b;
    vp.batch_size = b;
    vp.draft_len = k;
    vp.vocab_size = v;
    vp.temperature = 1.0f;
    vp.rng = {888ull, 11ull, 0ull};
    vp.variant = specverify::KernelVariant::FusedOneLaunchBlockPerRow;
    specverify::VerifyOutputs vout{d_cnt, d_next};
    ASSERT_EQ(specverify::verify(vp, vout), specverify::Status::Ok);

    specverify::SampleParams sp{};
    sp.logits = d_pk;
    sp.dtype = specverify::DType::F32;
    sp.num_contexts = b;
    sp.batch_size = b;
    sp.num_positions = 1;
    sp.vocab_size = v;
    sp.temperature = 1.0f;
    sp.rng = {888ull, 11ull, 0ull};
    sp.purpose = specverify::RngPurpose::ResampleUniform;
    sp.method = specverify::SampleMethod::InverseCdf;
    // Verify bonus path uses pos = k (2), whereas sample_categorical uses pos = 0; pass external_u for exact check
    std::vector<float> ext_u = {0.1f, 0.4f, 0.7f, 0.9f};
    float* d_u = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, ext_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_u, ext_u.data(), ext_u.size() * sizeof(float), cudaMemcpyHostToDevice));
    vp.external_resample_u = d_u;
    sp.external_u = d_u;
    ASSERT_EQ(specverify::verify(vp, vout), specverify::Status::Ok);
    ASSERT_EQ(specverify::sample_categorical(sp, d_samp), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> hc(b), hn(b), hs(b);
    CUDA_CHECK(cudaMemcpy(hc.data(), d_cnt, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hn.data(), d_next, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs.data(), d_samp, b * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < b; ++i) {
        EXPECT_EQ(hc[i], k);
        EXPECT_EQ(hn[i], hs[i]);
    }

    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_pk));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_samp));
    CUDA_CHECK(cudaFree(d_u));
}

}
