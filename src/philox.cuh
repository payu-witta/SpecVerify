#pragma once

#include <cstdint>

#include "specverify/types.hpp"

#ifdef __CUDACC__
#define SV_HD __host__ __device__ inline
#else
#define SV_HD inline
#endif

namespace specverify {

SV_HD void philox4x32_10_block(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1, uint32_t out[4]) {
    for (int r = 0; r < kPhiloxRounds; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kPhiloxM0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(kPhiloxM1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

SV_HD float u32_to_uniform24(uint32_t r) {
    return static_cast<float>(r >> 8) * kUniformScale24;
}

SV_HD float u32_to_uniform23_open(uint32_t r) {
    return (static_cast<float>(r >> 9) + 0.5f) * kUniformScale23;
}

SV_HD float philox_uniform24(
    const RngConfig& rng, uint64_t global_row, int32_t pos, RngPurpose purpose) {
    uint32_t k0 = static_cast<uint32_t>(rng.seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(rng.seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(global_row & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(rng.step & 0xFFFFFFFFull);
    uint32_t c3 = (static_cast<uint32_t>(purpose) & 0xFFu) |
                  ((static_cast<uint32_t>(rng.step >> 32) & 0xFFFFu) << 8) |
                  ((static_cast<uint32_t>(global_row >> 32) & 0xFFu) << 24);
    uint32_t out[4];
    philox4x32_10_block(c0, c1, c2, c3, k0, k1, out);
    return u32_to_uniform24(out[0]);
}

SV_HD float philox_gumbel_u23_open(
    const RngConfig& rng, uint64_t global_row, int32_t pos, int32_t v) {
    uint32_t k0 = static_cast<uint32_t>(rng.seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(rng.seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(global_row & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(v >> 2);
    uint32_t c3 = static_cast<uint32_t>(RngPurpose::GumbelNoise) |
                  ((static_cast<uint32_t>(rng.step) & 0xFFFFFFu) << 8);
    uint32_t out[4];
    philox4x32_10_block(c0, c1, c2, c3, k0, k1, out);
    return u32_to_uniform23_open(out[v & 3]);
}

}
