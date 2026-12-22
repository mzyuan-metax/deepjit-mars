#pragma once

#include <cstdint>

#include <torch/csrc/stable/accelerator.h>

#include <hc_runtime.h>

namespace deep_jit::hpcc {

// Returns the current PyTorch stream (HPCC runtime stream handle) through the
// PyTorch stable ABI.
inline hcStream_t get_current_hpcc_stream(const int32_t device_index) {
    auto stream = torch::stable::accelerator::getCurrentStream(device_index);
    return reinterpret_cast<hcStream_t>(stream.nativeHandle());
}

}  // namespace deep_jit::hpcc
