#include "specverify/specverify.hpp"

#include <cstddef>
#include <cstdint>

namespace specverify {

Status host_sequential_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag);
Status launch_naive_pilot_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream);
Status launch_fused_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream);
Status launch_unfused_verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream);

namespace {

inline size_t align16(size_t n) {
    return (n + 15u) & ~size_t(15u);
}

}

size_t verify_workspace_bytes(const VerifyParams& params) {
    if (params.batch_size <= 0 || params.draft_len <= 0 || params.vocab_size <= 0) {
        return 0;
    }
    size_t b = static_cast<size_t>(params.batch_size);
    size_t k = static_cast<size_t>(params.draft_len);
    size_t v = static_cast<size_t>(params.vocab_size);

    switch (params.variant) {
        case KernelVariant::FusedTwoLaunchBlockPerRow:
            return align16(2u * b * sizeof(float));
        case KernelVariant::FusedTwoLaunchBlockPerPos:
            return align16((b * (k + 1u) + b * k) * sizeof(float) + b * k);
        case KernelVariant::FusedOneLaunchBlockPerPos:
            return align16(b * (k + 1u) * (sizeof(int32_t) + sizeof(float)) + b * k);
        case KernelVariant::UnfusedGpu:
            return align16((b * (k + 1u) * v + b * k * v + b * v) * sizeof(float) + b * k);
        case KernelVariant::FusedOneLaunchBlockPerRow:
        case KernelVariant::FusedSharedMemReduce:
        case KernelVariant::FusedGumbelMax:
        case KernelVariant::HostSequentialCpp:
        case KernelVariant::NaivePilot:
            return 0;
    }
    return 0;
}

Status verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag, void* stream) {
    if (params.num_contexts <= 0 || params.batch_size <= 0 || params.draft_len <= 0 ||
        params.draft_len > 32 || params.vocab_size <= 0) {
        return Status::InvalidArg;
    }
    if (params.temperature < 0.0f) {
        return Status::InvalidArg;
    }
    if (!params.target_logits || !params.draft_logits || !params.draft_tokens) {
        return Status::InvalidArg;
    }
    if (!out.accepted_counts || !out.next_tokens) {
        return Status::InvalidArg;
    }
    if (params.dtype != DType::F32 && params.dtype != DType::F16 && params.dtype != DType::BF16) {
        return Status::UnsupportedDType;
    }

    size_t needed = verify_workspace_bytes(params);
    if (needed > 0 && (!params.workspace || params.workspace_size < needed)) {
        return Status::InsufficientWorkspace;
    }

    switch (params.variant) {
        case KernelVariant::HostSequentialCpp:
            return host_sequential_verify(params, out, diag);
        case KernelVariant::NaivePilot:
            return launch_naive_pilot_verify(params, out, diag, stream);
        case KernelVariant::UnfusedGpu:
            return launch_unfused_verify(params, out, diag, stream);
        case KernelVariant::FusedOneLaunchBlockPerRow:
        case KernelVariant::FusedTwoLaunchBlockPerRow:
        case KernelVariant::FusedTwoLaunchBlockPerPos:
        case KernelVariant::FusedOneLaunchBlockPerPos:
        case KernelVariant::FusedSharedMemReduce:
        case KernelVariant::FusedGumbelMax:
            return launch_fused_verify(params, out, diag, stream);
    }
    return Status::UnsupportedVariant;
}

}
