#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "specverify/specverify.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::cerr << "CUDA error: " << cudaGetErrorString(err_) << "\n";    \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

struct VariantInfo {
    specverify::KernelVariant variant;
    const char* name;
    int32_t launches;
};

constexpr VariantInfo kVariants[] = {
    {specverify::KernelVariant::FusedOneLaunchBlockPerRow, "FusedOneLaunchBlockPerRow", 1},
    {specverify::KernelVariant::FusedTwoLaunchBlockPerRow, "FusedTwoLaunchBlockPerRow", 2},
    {specverify::KernelVariant::FusedTwoLaunchBlockPerPos, "FusedTwoLaunchBlockPerPos", 2},
    {specverify::KernelVariant::FusedOneLaunchBlockPerPos, "FusedOneLaunchBlockPerPos", 2},
    {specverify::KernelVariant::UnfusedGpu, "UnfusedGpu", 5},
    {specverify::KernelVariant::FusedSharedMemReduce, "FusedSharedMemReduce", 1},
    {specverify::KernelVariant::FusedGumbelMax, "FusedGumbelMax", 1},
    {specverify::KernelVariant::NaivePilot, "NaivePilot", 1},
    {specverify::KernelVariant::HostSequentialCpp, "HostSequentialCpp", 0}
};

double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

struct BenchStats {
    std::string name;
    double dev_med_us;
    double dev_p99_us;
    double dev_iqr_us;
    double wall_med_us;
    double wall_p99_us;
    double wall_iqr_us;
    size_t workspace_bytes;
    int32_t launches;
    size_t min_read_bytes;
};

BenchStats run_one(
    const VariantInfo& vi,
    specverify::DType dtype,
    int32_t b,
    int32_t k,
    int32_t v,
    int32_t tpb,
    int32_t warmup,
    int32_t iters,
    const void* h_p,
    const void* h_q,
    const int32_t* h_tok,
    const void* d_p,
    const void* d_q,
    const int32_t* d_tok,
    int32_t* d_cnt,
    int32_t* d_next,
    std::vector<int32_t>& h_cnt,
    std::vector<int32_t>& h_next) {
    size_t elem_size = (dtype == specverify::DType::F32) ? 4u : 2u;
    size_t min_read = (static_cast<size_t>(b) * (k + 1) * v + static_cast<size_t>(b) * k * v) * elem_size;

    specverify::VerifyParams p{};
    p.dtype = dtype;
    p.num_contexts = b;
    p.batch_size = b;
    p.draft_len = k;
    p.vocab_size = v;
    p.temperature = 1.0f;
    p.rng = {2025ull, 1ull, 0ull};
    p.variant = vi.variant;
    p.launch.threads_per_block = tpb;

    size_t ws_bytes = specverify::verify_workspace_bytes(p);
    void* d_ws = nullptr;
    if (ws_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    }

    if (vi.variant == specverify::KernelVariant::HostSequentialCpp) {
        p.target_logits = h_p;
        p.draft_logits = h_q;
        p.draft_tokens = h_tok;
        specverify::VerifyOutputs out{h_cnt.data(), h_next.data()};
        for (int i = 0; i < warmup; ++i) {
            specverify::verify(p, out);
        }
        std::vector<double> wall_us(iters);
        for (int i = 0; i < iters; ++i) {
            p.rng.step = static_cast<uint64_t>(i);
            auto t0 = std::chrono::steady_clock::now();
            specverify::verify(p, out);
            auto t1 = std::chrono::steady_clock::now();
            wall_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        return {
            vi.name, 0.0, 0.0, 0.0,
            percentile(wall_us, 0.5), percentile(wall_us, 0.99),
            percentile(wall_us, 0.75) - percentile(wall_us, 0.25),
            ws_bytes, vi.launches, min_read
        };
    }

    p.target_logits = d_p;
    p.draft_logits = d_q;
    p.draft_tokens = d_tok;
    p.workspace = d_ws;
    p.workspace_size = ws_bytes;
    specverify::VerifyOutputs out{d_cnt, d_next};

    for (int i = 0; i < warmup; ++i) {
        specverify::Status st = specverify::verify(p, out);
        if (st != specverify::Status::Ok) {
            std::cerr << "Verify failed for " << vi.name << ": " << specverify::status_string(st) << "\n";
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    std::vector<double> dev_us(iters);
    std::vector<double> wall_us(iters);
    for (int i = 0; i < iters; ++i) {
        p.rng.step = static_cast<uint64_t>(i);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(ev_start, nullptr));
        specverify::verify(p, out);
        CUDA_CHECK(cudaEventRecord(ev_stop, nullptr));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        auto t1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        dev_us[i] = static_cast<double>(ms) * 1000.0;
        wall_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    if (d_ws) {
        CUDA_CHECK(cudaFree(d_ws));
    }

    return {
        vi.name,
        percentile(dev_us, 0.5), percentile(dev_us, 0.99),
        percentile(dev_us, 0.75) - percentile(dev_us, 0.25),
        percentile(wall_us, 0.5), percentile(wall_us, 0.99),
        percentile(wall_us, 0.75) - percentile(wall_us, 0.25),
        ws_bytes, vi.launches, min_read
    };
}

}

int main(int argc, char** argv) {
    std::string variant_arg = "all";
    std::string dtype_arg = "f32";
    std::string json_out;
    int32_t b = 4;
    int32_t k = 4;
    int32_t v = 49152;
    int32_t tpb = 256;
    int32_t warmup = 5;
    int32_t iters = 30;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--variant") {
            variant_arg = next_val();
        } else if (arg == "--dtype") {
            dtype_arg = next_val();
        } else if (arg == "--B") {
            b = std::stoi(next_val());
        } else if (arg == "--K") {
            k = std::stoi(next_val());
        } else if (arg == "--V") {
            v = std::stoi(next_val());
        } else if (arg == "--threads") {
            tpb = std::stoi(next_val());
        } else if (arg == "--warmup") {
            warmup = std::stoi(next_val());
        } else if (arg == "--iters") {
            iters = std::stoi(next_val());
        } else if (arg == "--json-out") {
            json_out = next_val();
        }
    }

    specverify::DType dtype = specverify::DType::F32;
    if (dtype_arg == "f16") {
        dtype = specverify::DType::F16;
    } else if (dtype_arg == "bf16") {
        dtype = specverify::DType::BF16;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> uid(0, v - 1);

    size_t p_n = static_cast<size_t>(b) * (k + 1) * v;
    size_t q_n = static_cast<size_t>(b) * k * v;
    std::vector<float> hp_f32(p_n), hq_f32(q_n);
    for (auto& x : hp_f32) {
        x = norm(rng);
    }
    for (auto& x : hq_f32) {
        x = norm(rng);
    }
    std::vector<int32_t> h_tok(static_cast<size_t>(b) * k);
    for (auto& x : h_tok) {
        x = uid(rng);
    }

    std::vector<__half> hp_f16, hq_f16;
    std::vector<__nv_bfloat16> hp_bf16, hq_bf16;
    const void* h_p = hp_f32.data();
    const void* h_q = hq_f32.data();
    size_t elem_size = 4;
    if (dtype == specverify::DType::F16) {
        elem_size = 2;
        hp_f16.resize(p_n);
        hq_f16.resize(q_n);
        for (size_t i = 0; i < p_n; ++i) {
            hp_f16[i] = __float2half(hp_f32[i]);
        }
        for (size_t i = 0; i < q_n; ++i) {
            hq_f16[i] = __float2half(hq_f32[i]);
        }
        h_p = hp_f16.data();
        h_q = hq_f16.data();
    } else if (dtype == specverify::DType::BF16) {
        elem_size = 2;
        hp_bf16.resize(p_n);
        hq_bf16.resize(q_n);
        for (size_t i = 0; i < p_n; ++i) {
            hp_bf16[i] = __float2bfloat16(hp_f32[i]);
        }
        for (size_t i = 0; i < q_n; ++i) {
            hq_bf16[i] = __float2bfloat16(hq_f32[i]);
        }
        h_p = hp_bf16.data();
        h_q = hq_bf16.data();
    }

    void *d_p = nullptr, *d_q = nullptr;
    int32_t *d_tok = nullptr, *d_cnt = nullptr, *d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, p_n * elem_size));
    CUDA_CHECK(cudaMalloc(&d_q, q_n * elem_size));
    CUDA_CHECK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_next, b * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_p, h_p, p_n * elem_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q, q_n * elem_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_cnt(b), h_next(b);
    std::vector<BenchStats> results;
    for (const auto& vi : kVariants) {
        if (variant_arg != "all" && variant_arg != vi.name) {
            continue;
        }
        if (vi.variant == specverify::KernelVariant::NaivePilot && dtype != specverify::DType::F32) {
            continue;
        }
        auto st = run_one(vi, dtype, b, k, v, tpb, warmup, iters, h_p, h_q, h_tok.data(),
                          d_p, d_q, d_tok, d_cnt, d_next, h_cnt, h_next);
        results.push_back(st);
        std::cout << st.name
                  << " dev_med_us=" << st.dev_med_us
                  << " dev_p99_us=" << st.dev_p99_us
                  << " dev_iqr_us=" << st.dev_iqr_us
                  << " wall_med_us=" << st.wall_med_us
                  << " ws_bytes=" << st.workspace_bytes
                  << " launches=" << st.launches
                  << " min_read_bytes=" << st.min_read_bytes << "\n";
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "[\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            jf << "  {\"variant\": \"" << r.name << "\", \"B\": " << b << ", \"K\": " << k
               << ", \"V\": " << v << ", \"dtype\": \"" << dtype_arg << "\", \"threads\": " << tpb
               << ", \"device_median_us\": " << r.dev_med_us
               << ", \"device_p99_us\": " << r.dev_p99_us
               << ", \"device_iqr_us\": " << r.dev_iqr_us
               << ", \"wall_median_us\": " << r.wall_med_us
               << ", \"wall_p99_us\": " << r.wall_p99_us
               << ", \"wall_iqr_us\": " << r.wall_iqr_us
               << ", \"workspace_bytes\": " << r.workspace_bytes
               << ", \"kernel_launches\": " << r.launches
               << ", \"min_read_bytes\": " << r.min_read_bytes << "}";
            jf << (i + 1 < results.size() ? ",\n" : "\n");
        }
        jf << "]\n";
    }

    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_next));
    return 0;
}
