#pragma once

#include <cstddef>
#include <cstdint>

namespace specverify {

constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
constexpr int kPhiloxRounds = 10;

// 2^-24 and 2^-23 are exact in both float32 and float64
constexpr float kUniformScale24 = 5.9604644775390625e-8f;
constexpr float kUniformScale23 = 1.1920928955078125e-7f;

enum class DType : int32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2
};

enum class Status : int32_t {
    Ok = 0,
    InvalidArg = 1,
    UnsupportedDType = 2,
    UnsupportedVariant = 3,
    InsufficientWorkspace = 4,
    CudaError = 5,
    NotImplemented = 6
};

enum class KernelVariant : int32_t {
    FusedTwoLaunchBlockPerRow = 0,
    FusedTwoLaunchBlockPerPos = 1,
    FusedOneLaunchBlockPerRow = 2,
    FusedOneLaunchBlockPerPos = 3,
    UnfusedGpu = 4,
    FusedSharedMemReduce = 5,
    FusedGumbelMax = 6,
    HostSequentialCpp = 7,
    NaivePilot = 8
};

enum class SampleMethod : int32_t {
    InverseCdf = 0,
    GumbelMax = 1
};

enum class RngPurpose : uint32_t {
    DraftSample = 0,
    AcceptUniform = 1,
    ResampleUniform = 2,
    GumbelNoise = 3
};

struct RngConfig {
    uint64_t seed = 0;
    uint64_t step = 0;
    uint64_t row_offset = 0;
};

struct LaunchConfig {
    int32_t threads_per_block = 256;
};

struct VerifyParams {
    const void* target_logits = nullptr;
    const void* draft_logits = nullptr;
    const int32_t* draft_tokens = nullptr;
    const int32_t* row_indices = nullptr;
    const float* external_accept_u = nullptr;
    const float* external_resample_u = nullptr;
    DType dtype = DType::F32;
    int32_t num_contexts = 0;
    int32_t batch_size = 0;
    int32_t draft_len = 0;
    int32_t vocab_size = 0;
    float temperature = 1.0f;
    RngConfig rng = {};
    KernelVariant variant = KernelVariant::FusedTwoLaunchBlockPerRow;
    LaunchConfig launch = {};
    void* workspace = nullptr;
    size_t workspace_size = 0;
};

struct VerifyOutputs {
    int32_t* accepted_counts = nullptr;
    int32_t* next_tokens = nullptr;
};

struct VerifyDiagnostics {
    uint8_t* raw_accept_flags = nullptr;
    float* accept_probs = nullptr;
    float* residual_mass = nullptr;
};

struct SampleParams {
    const void* logits = nullptr;
    const int32_t* row_indices = nullptr;
    const float* external_u = nullptr;
    DType dtype = DType::F32;
    int32_t num_contexts = 0;
    int32_t batch_size = 0;
    int32_t num_positions = 1;
    int32_t vocab_size = 0;
    float temperature = 1.0f;
    RngConfig rng = {};
    RngPurpose purpose = RngPurpose::DraftSample;
    SampleMethod method = SampleMethod::InverseCdf;
    LaunchConfig launch = {};
};

}
