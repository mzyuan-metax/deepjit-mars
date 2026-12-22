#pragma once

#include <hc_runtime.h>

#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/lazy.hpp>

namespace deep_jit::hpcc::driver {

DJ_DECL_LAZY_DL_HANDLE(get_hpcc_handle, "libhcruntime.so");

DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcGetErrorName);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcGetErrorString);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcGetDevice);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcGetDeviceProperties);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcDeviceGetAttribute);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcFuncSetAttribute);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleLoadData);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleUnload);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleGetFunction);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleGetFunctionCount);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleLaunchKernelEx);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcModuleLaunchKernel);
DJ_DECL_LAZY_DL_FUNCTION(get_hpcc_handle, hcGetLastError);

inline void check_hpcc(const hcError_t error, const char* expression) {
    if (error == hcSuccess)
        return;

    const char* error_name = lazy_hcGetErrorName(error);
    const char* error_description = lazy_hcGetErrorString(error);
    DJ_PANIC("{} failed with HPCC error {} ({}): {}",
             expression,
             static_cast<int>(error),
             error_name == nullptr ? "unknown" : error_name,
             error_description == nullptr ? "unknown" : error_description);
}

#ifndef DJ_HPCC_DRIVER_CHECK
#define DJ_HPCC_DRIVER_CHECK(expr) ::deep_jit::hpcc::driver::check_hpcc((expr), #expr)
#endif

}  // namespace deep_jit::hpcc::driver
