#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "specverify/specverify.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        ASSERT_EQ(err_, cudaSuccess) << cudaGetErrorString(err_);               \
    } while (0)

namespace {

TEST(PilotKernelTest, UnsupportedVariantReturnsUnsupportedVariant) {
    specverify::VerifyParams p{};
    int dummy = 0;
    p.target_logits = &dummy;
    p.draft_logits = &dummy;
    p.draft_tokens = &dummy;
    p.num_contexts = 1;
    p.batch_size = 1;
    p.draft_len = 1;
    p.vocab_size = 4;
    p.variant = static_cast<specverify::KernelVariant>(99);

    specverify::VerifyOutputs out{};
    out.accepted_counts = &dummy;
    out.next_tokens = &dummy;

    EXPECT_EQ(specverify::verify(p, out), specverify::Status::UnsupportedVariant);
}

TEST(PilotKernelTest, NaivePilotGreedyAndRowIndices) {
    constexpr int32_t num_ctx = 2;
    constexpr int32_t batch = 2;
    constexpr int32_t draft_len = 2;
    constexpr int32_t vocab = 4;

    std::vector<float> h_target(num_ctx * (draft_len + 1) * vocab, 0.0f);
    std::vector<float> h_draft(num_ctx * draft_len * vocab, 0.0f);
    // ctx 0: argmax at pos 0 is 2, pos 1 is 1, pos 2 is 3
    h_target[(0 * 3 + 0) * vocab + 2] = 5.0f;
    h_target[(0 * 3 + 1) * vocab + 1] = 5.0f;
    h_target[(0 * 3 + 2) * vocab + 3] = 5.0f;
    // ctx 1: argmax at pos 0 is 0, pos 1 is 2, pos 2 is 1
    h_target[(1 * 3 + 0) * vocab + 0] = 5.0f;
    h_target[(1 * 3 + 1) * vocab + 2] = 5.0f;
    h_target[(1 * 3 + 2) * vocab + 1] = 5.0f;

    // batch row 0 -> ctx 1 (draft [0, 1] -> rejects at pos 1, emits 2)
    // batch row 1 -> ctx 0 (draft [2, 1] -> accepts both, emits bonus 3)
    std::vector<int32_t> h_tokens = {0, 1, 2, 1};
    std::vector<int32_t> h_row_idx = {1, 0};

    float* d_target = nullptr;
    float* d_draft = nullptr;
    int32_t* d_tokens = nullptr;
    int32_t* d_row_idx = nullptr;
    int32_t* d_counts = nullptr;
    int32_t* d_next = nullptr;

    CUDA_CHECK(cudaMalloc(&d_target, h_target.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_draft, h_draft.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tokens, h_tokens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_row_idx, h_row_idx.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_counts, batch * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, batch * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_target, h_target.data(), h_target.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_draft, h_draft.data(), h_draft.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), h_tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_row_idx, h_row_idx.data(), h_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    specverify::VerifyParams p{};
    p.target_logits = d_target;
    p.draft_logits = d_draft;
    p.draft_tokens = d_tokens;
    p.row_indices = d_row_idx;
    p.dtype = specverify::DType::F32;
    p.num_contexts = num_ctx;
    p.batch_size = batch;
    p.draft_len = draft_len;
    p.vocab_size = vocab;
    p.temperature = 0.0f;
    p.variant = specverify::KernelVariant::NaivePilot;

    specverify::VerifyOutputs out{d_counts, d_next};
    ASSERT_EQ(specverify::verify(p, out), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_counts(batch, -1);
    std::vector<int32_t> h_next(batch, -1);
    CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, batch * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_next.data(), d_next, batch * sizeof(int32_t), cudaMemcpyDeviceToHost));

    EXPECT_EQ(h_counts[0], 1);
    EXPECT_EQ(h_next[0], 2);
    EXPECT_EQ(h_counts[1], 2);
    EXPECT_EQ(h_next[1], 3);

    CUDA_CHECK(cudaFree(d_target));
    CUDA_CHECK(cudaFree(d_draft));
    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_row_idx));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_next));
}

TEST(PilotKernelTest, NaivePilotStochasticAndPhiloxParity) {
    constexpr uint64_t seed = 0x123456789abcdef0ull;
    std::vector<uint32_t> h_cnt = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<uint32_t> h_out_host(8, 0);
    std::vector<uint32_t> h_out_dev(8, 0);

    ASSERT_EQ(
        specverify::philox4x32_10_batch(seed, h_cnt.data(), h_out_host.data(), 2, false),
        specverify::Status::Ok);

    uint32_t* d_cnt = nullptr;
    uint32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out_dev.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ASSERT_EQ(specverify::philox4x32_10_batch(seed, d_cnt, d_out, 2, true), specverify::Status::Ok);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_dev.data(), d_out, h_out_dev.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < h_out_host.size(); ++i) {
        EXPECT_EQ(h_out_host[i], h_out_dev[i]);
    }

    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_out));
}

}
