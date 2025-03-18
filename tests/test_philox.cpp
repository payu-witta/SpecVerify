#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "specverify/specverify.hpp"
#include "../src/philox.cuh"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        ASSERT_EQ(err_, cudaSuccess) << cudaGetErrorString(err_);               \
    } while (0)

namespace {

struct KatCase {
    uint64_t seed;
    uint32_t c[4];
    uint32_t expected[4];
};

// Official Random123 v1.14.0 tests/kat_vectors for philox4x32 10
constexpr KatCase kPhiloxKatCases[] = {
    {0x0000000000000000ull,
     {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
     {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
    {0xffffffffffffffffull,
     {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
     {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
    {(0x299f31d0ull << 32) | 0xa4093822ull,
     {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
     {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}}
};

TEST(PhiloxTest, Random123KatHostAndDevice) {
    for (const auto& tc : kPhiloxKatCases) {
        uint32_t h_out[4] = {0, 0, 0, 0};
        ASSERT_EQ(
            specverify::philox4x32_10_batch(tc.seed, tc.c, h_out, 1, false),
            specverify::Status::Ok);

        uint32_t* d_c = nullptr;
        uint32_t* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_c, 4 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, 4 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_c, tc.c, 4 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        ASSERT_EQ(
            specverify::philox4x32_10_batch(tc.seed, d_c, d_out, 1, true),
            specverify::Status::Ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t h_dev[4] = {0, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(h_dev, d_out, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_c));
        CUDA_CHECK(cudaFree(d_out));

        for (int j = 0; j < 4; ++j) {
            EXPECT_EQ(h_out[j], tc.expected[j]);
            EXPECT_EQ(h_dev[j], tc.expected[j]);
        }
    }
}

TEST(PhiloxTest, UniformDomainBounds) {
    EXPECT_FLOAT_EQ(specverify::u32_to_uniform24(0x00000000u), 0.0f);
    float u_max = specverify::u32_to_uniform24(0xFFFFFFFFu);
    EXPECT_LT(u_max, 1.0f);
    EXPECT_FLOAT_EQ(u_max, 1.0f - specverify::kUniformScale24);

    float u_open_min = specverify::u32_to_uniform23_open(0x00000000u);
    float u_open_max = specverify::u32_to_uniform23_open(0xFFFFFFFFu);
    EXPECT_GT(u_open_min, 0.0f);
    EXPECT_LT(u_open_max, 1.0f);
}

TEST(HostSequentialTest, GreedyAndStochasticF16Bf16) {
    constexpr int32_t b = 2;
    constexpr int32_t k = 2;
    constexpr int32_t v = 4;
    std::vector<uint16_t> p_f16(b * (k + 1) * v, 0x0000u);
    std::vector<uint16_t> q_f16(b * k * v, 0x0000u);
    // 0x4000 in fp16 is 2.0
    p_f16[(0 * 3 + 0) * v + 1] = 0x4000u;
    p_f16[(0 * 3 + 1) * v + 2] = 0x4000u;
    p_f16[(0 * 3 + 2) * v + 3] = 0x4000u;
    p_f16[(1 * 3 + 0) * v + 3] = 0x4000u;

    std::vector<int32_t> tokens = {1, 2, 0, 0};
    std::vector<int32_t> counts(b, -1);
    std::vector<int32_t> next_tok(b, -1);

    specverify::VerifyParams p{};
    p.target_logits = p_f16.data();
    p.draft_logits = q_f16.data();
    p.draft_tokens = tokens.data();
    p.dtype = specverify::DType::F16;
    p.num_contexts = b;
    p.batch_size = b;
    p.draft_len = k;
    p.vocab_size = v;
    p.temperature = 0.0f;
    p.variant = specverify::KernelVariant::HostSequentialCpp;

    specverify::VerifyOutputs out{counts.data(), next_tok.data()};
    ASSERT_EQ(specverify::verify(p, out), specverify::Status::Ok);
    EXPECT_EQ(counts[0], 2);
    EXPECT_EQ(next_tok[0], 3);
    EXPECT_EQ(counts[1], 0);
    EXPECT_EQ(next_tok[1], 3);

    // bf16: 0x4000 is 2.0
    std::vector<uint16_t> p_bf16(b * (k + 1) * v, 0x0000u);
    std::vector<uint16_t> q_bf16(b * k * v, 0x0000u);
    p_bf16[(0 * 3 + 0) * v + 1] = 0x4000u;
    p_bf16[(0 * 3 + 1) * v + 2] = 0x4000u;
    p_bf16[(0 * 3 + 2) * v + 3] = 0x4000u;
    p_bf16[(1 * 3 + 0) * v + 3] = 0x4000u;
    p.target_logits = p_bf16.data();
    p.draft_logits = q_bf16.data();
    p.dtype = specverify::DType::BF16;
    ASSERT_EQ(specverify::verify(p, out), specverify::Status::Ok);
    EXPECT_EQ(counts[0], 2);
    EXPECT_EQ(next_tok[0], 3);
    EXPECT_EQ(counts[1], 0);
    EXPECT_EQ(next_tok[1], 3);
}

}
