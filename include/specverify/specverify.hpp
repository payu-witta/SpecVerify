#pragma once

#include <cstddef>
#include <cstdint>

#include "specverify/types.hpp"

namespace specverify {

const char* status_string(Status s);

size_t verify_workspace_bytes(const VerifyParams& params);

Status verify(const VerifyParams& params, VerifyOutputs& out, const VerifyDiagnostics* diag = nullptr, void* stream = nullptr);

Status sample_categorical(const SampleParams& params, int32_t* out_tokens, void* stream = nullptr);

Status philox4x32_10_batch(uint64_t seed, const uint32_t* counters, uint32_t* out, int32_t count, bool on_device, void* stream = nullptr);

}
