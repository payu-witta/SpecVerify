#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

#include <cstdint>

#include "specverify/specverify.hpp"

namespace py = pybind11;

namespace {

uintptr_t cuda_current_stream_ptr() {
    return 0;
}

specverify::Status cuda_sync_stream(uintptr_t stream_ptr) {
    cudaError_t err = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr));
    return err == cudaSuccess ? specverify::Status::Ok : specverify::Status::CudaError;
}

size_t py_verify_workspace_bytes(
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    specverify::DType dtype,
    specverify::KernelVariant variant,
    int32_t threads_per_block) {
    specverify::VerifyParams p{};
    p.num_contexts = num_contexts;
    p.batch_size = batch_size;
    p.draft_len = draft_len;
    p.vocab_size = vocab_size;
    p.dtype = dtype;
    p.variant = variant;
    p.launch.threads_per_block = threads_per_block;
    return specverify::verify_workspace_bytes(p);
}

specverify::Status py_verify(
    uintptr_t target_logits_ptr,
    uintptr_t draft_logits_ptr,
    uintptr_t draft_tokens_ptr,
    uintptr_t accepted_counts_ptr,
    uintptr_t next_tokens_ptr,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    specverify::DType dtype,
    float temperature,
    uint64_t seed,
    uint64_t step,
    uint64_t row_offset,
    specverify::KernelVariant variant,
    int32_t threads_per_block,
    uintptr_t row_indices_ptr,
    uintptr_t external_accept_u_ptr,
    uintptr_t external_resample_u_ptr,
    uintptr_t workspace_ptr,
    size_t workspace_size,
    uintptr_t raw_accept_flags_ptr,
    uintptr_t accept_probs_ptr,
    uintptr_t residual_mass_ptr,
    uintptr_t stream_ptr) {
    specverify::VerifyParams p{};
    p.target_logits = reinterpret_cast<const void*>(target_logits_ptr);
    p.draft_logits = reinterpret_cast<const void*>(draft_logits_ptr);
    p.draft_tokens = reinterpret_cast<const int32_t*>(draft_tokens_ptr);
    p.row_indices = reinterpret_cast<const int32_t*>(row_indices_ptr);
    p.external_accept_u = reinterpret_cast<const float*>(external_accept_u_ptr);
    p.external_resample_u = reinterpret_cast<const float*>(external_resample_u_ptr);
    p.dtype = dtype;
    p.num_contexts = num_contexts;
    p.batch_size = batch_size;
    p.draft_len = draft_len;
    p.vocab_size = vocab_size;
    p.temperature = temperature;
    p.rng.seed = seed;
    p.rng.step = step;
    p.rng.row_offset = row_offset;
    p.variant = variant;
    p.launch.threads_per_block = threads_per_block;
    p.workspace = reinterpret_cast<void*>(workspace_ptr);
    p.workspace_size = workspace_size;

    specverify::VerifyOutputs out{};
    out.accepted_counts = reinterpret_cast<int32_t*>(accepted_counts_ptr);
    out.next_tokens = reinterpret_cast<int32_t*>(next_tokens_ptr);

    specverify::VerifyDiagnostics diag{};
    diag.raw_accept_flags = reinterpret_cast<uint8_t*>(raw_accept_flags_ptr);
    diag.accept_probs = reinterpret_cast<float*>(accept_probs_ptr);
    diag.residual_mass = reinterpret_cast<float*>(residual_mass_ptr);
    bool has_diag = (raw_accept_flags_ptr != 0) || (accept_probs_ptr != 0) || (residual_mass_ptr != 0);

    return specverify::verify(
        p, out, has_diag ? &diag : nullptr, reinterpret_cast<void*>(stream_ptr));
}

specverify::Status py_sample_categorical(
    uintptr_t logits_ptr,
    uintptr_t out_tokens_ptr,
    int32_t num_contexts,
    int32_t batch_size,
    int32_t num_positions,
    int32_t vocab_size,
    specverify::DType dtype,
    float temperature,
    uint64_t seed,
    uint64_t step,
    uint64_t row_offset,
    specverify::RngPurpose purpose,
    specverify::SampleMethod method,
    int32_t threads_per_block,
    uintptr_t row_indices_ptr,
    uintptr_t external_u_ptr,
    uintptr_t stream_ptr) {
    specverify::SampleParams p{};
    p.logits = reinterpret_cast<const void*>(logits_ptr);
    p.row_indices = reinterpret_cast<const int32_t*>(row_indices_ptr);
    p.external_u = reinterpret_cast<const float*>(external_u_ptr);
    p.dtype = dtype;
    p.num_contexts = num_contexts;
    p.batch_size = batch_size;
    p.num_positions = num_positions;
    p.vocab_size = vocab_size;
    p.temperature = temperature;
    p.rng.seed = seed;
    p.rng.step = step;
    p.rng.row_offset = row_offset;
    p.purpose = purpose;
    p.method = method;
    p.launch.threads_per_block = threads_per_block;

    return specverify::sample_categorical(
        p, reinterpret_cast<int32_t*>(out_tokens_ptr), reinterpret_cast<void*>(stream_ptr));
}

specverify::Status py_philox4x32_10_batch(
    uint64_t seed,
    uintptr_t counters_ptr,
    uintptr_t out_ptr,
    int32_t count,
    bool on_device,
    uintptr_t stream_ptr) {
    return specverify::philox4x32_10_batch(
        seed,
        reinterpret_cast<const uint32_t*>(counters_ptr),
        reinterpret_cast<uint32_t*>(out_ptr),
        count,
        on_device,
        reinterpret_cast<void*>(stream_ptr));
}

}

PYBIND11_MODULE(_specverify, m) {
    py::enum_<specverify::DType>(m, "DType")
        .value("F32", specverify::DType::F32)
        .value("F16", specverify::DType::F16)
        .value("BF16", specverify::DType::BF16);

    py::enum_<specverify::Status>(m, "Status")
        .value("Ok", specverify::Status::Ok)
        .value("InvalidArg", specverify::Status::InvalidArg)
        .value("UnsupportedDType", specverify::Status::UnsupportedDType)
        .value("UnsupportedVariant", specverify::Status::UnsupportedVariant)
        .value("InsufficientWorkspace", specverify::Status::InsufficientWorkspace)
        .value("CudaError", specverify::Status::CudaError)
        .value("NotImplemented", specverify::Status::NotImplemented);

    py::enum_<specverify::KernelVariant>(m, "KernelVariant")
        .value("FusedTwoLaunchBlockPerRow", specverify::KernelVariant::FusedTwoLaunchBlockPerRow)
        .value("FusedTwoLaunchBlockPerPos", specverify::KernelVariant::FusedTwoLaunchBlockPerPos)
        .value("FusedOneLaunchBlockPerRow", specverify::KernelVariant::FusedOneLaunchBlockPerRow)
        .value("FusedOneLaunchBlockPerPos", specverify::KernelVariant::FusedOneLaunchBlockPerPos)
        .value("UnfusedGpu", specverify::KernelVariant::UnfusedGpu)
        .value("FusedSharedMemReduce", specverify::KernelVariant::FusedSharedMemReduce)
        .value("FusedGumbelMax", specverify::KernelVariant::FusedGumbelMax)
        .value("HostSequentialCpp", specverify::KernelVariant::HostSequentialCpp)
        .value("NaivePilot", specverify::KernelVariant::NaivePilot);

    py::enum_<specverify::SampleMethod>(m, "SampleMethod")
        .value("InverseCdf", specverify::SampleMethod::InverseCdf)
        .value("GumbelMax", specverify::SampleMethod::GumbelMax);

    py::enum_<specverify::RngPurpose>(m, "RngPurpose")
        .value("DraftSample", specverify::RngPurpose::DraftSample)
        .value("AcceptUniform", specverify::RngPurpose::AcceptUniform)
        .value("ResampleUniform", specverify::RngPurpose::ResampleUniform)
        .value("GumbelNoise", specverify::RngPurpose::GumbelNoise);

    m.def("status_string", &specverify::status_string, py::arg("s"));
    m.def("cuda_current_stream_ptr", &cuda_current_stream_ptr);
    m.def("cuda_sync_stream", &cuda_sync_stream, py::arg("stream_ptr") = 0);

    m.def("verify_workspace_bytes", &py_verify_workspace_bytes,
        py::arg("num_contexts"),
        py::arg("batch_size"),
        py::arg("draft_len"),
        py::arg("vocab_size"),
        py::arg("dtype") = specverify::DType::F32,
        py::arg("variant") = specverify::KernelVariant::FusedTwoLaunchBlockPerRow,
        py::arg("threads_per_block") = 256);

    m.def("verify", &py_verify,
        py::arg("target_logits_ptr"),
        py::arg("draft_logits_ptr"),
        py::arg("draft_tokens_ptr"),
        py::arg("accepted_counts_ptr"),
        py::arg("next_tokens_ptr"),
        py::arg("num_contexts"),
        py::arg("batch_size"),
        py::arg("draft_len"),
        py::arg("vocab_size"),
        py::arg("dtype") = specverify::DType::F32,
        py::arg("temperature") = 1.0f,
        py::arg("seed") = 0,
        py::arg("step") = 0,
        py::arg("row_offset") = 0,
        py::arg("variant") = specverify::KernelVariant::FusedTwoLaunchBlockPerRow,
        py::arg("threads_per_block") = 256,
        py::arg("row_indices_ptr") = 0,
        py::arg("external_accept_u_ptr") = 0,
        py::arg("external_resample_u_ptr") = 0,
        py::arg("workspace_ptr") = 0,
        py::arg("workspace_size") = 0,
        py::arg("raw_accept_flags_ptr") = 0,
        py::arg("accept_probs_ptr") = 0,
        py::arg("residual_mass_ptr") = 0,
        py::arg("stream_ptr") = 0);

    m.def("sample_categorical", &py_sample_categorical,
        py::arg("logits_ptr"),
        py::arg("out_tokens_ptr"),
        py::arg("num_contexts"),
        py::arg("batch_size"),
        py::arg("num_positions"),
        py::arg("vocab_size"),
        py::arg("dtype") = specverify::DType::F32,
        py::arg("temperature") = 1.0f,
        py::arg("seed") = 0,
        py::arg("step") = 0,
        py::arg("row_offset") = 0,
        py::arg("purpose") = specverify::RngPurpose::DraftSample,
        py::arg("method") = specverify::SampleMethod::InverseCdf,
        py::arg("threads_per_block") = 256,
        py::arg("row_indices_ptr") = 0,
        py::arg("external_u_ptr") = 0,
        py::arg("stream_ptr") = 0);

    m.def("philox4x32_10_batch", &py_philox4x32_10_batch,
        py::arg("seed"),
        py::arg("counters_ptr"),
        py::arg("out_ptr"),
        py::arg("count"),
        py::arg("on_device") = true,
        py::arg("stream_ptr") = 0);
}
