#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include <deep_jit/backend/hpcc/driver.hpp>
#include <deep_jit/utils/exception.hpp>

namespace deep_jit::hpcc {

class Device {
    hcDeviceProp_t prop{};
    int64_t clock_rate = 0;
    bool initialized = false;

public:
    const hcDeviceProp_t& get_prop() {
        if (not initialized) {
            int device_index = 0;
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcGetDevice(&device_index));
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcGetDeviceProperties(&prop, device_index));
            initialized = true;
        }
        return prop;
    }

    int get_num_sms() { return get_prop().multiProcessorCount; }

    int get_num_l2_cache_bytes() { return get_prop().l2CacheSize; }

    int get_num_smem_bytes() { return static_cast<int>(get_prop().sharedMemPerBlockOptin); }

    int64_t get_clock_rate() {
        if (clock_rate == 0) {
            int device_index = 0;
            int rate = 0;
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcGetDevice(&device_index));
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcDeviceGetAttribute(
                &rate, hcDeviceAttributeClockRate, device_index));
            clock_rate = static_cast<int64_t>(rate) * 1000;
        }
        return clock_rate;
    }

    int get_arch_major() { return get_prop().major; }

    int get_arch_minor() { return get_prop().minor; }

    std::pair<int, int> get_arch_pair() { return {get_arch_major(), get_arch_minor()}; }

    // Returns the htcc offload arch name (e.g. htcore1000) or "native" when
    // the runtime cannot map the device to a concrete target.
    std::string get_arch(const bool = true, const bool = false) {
        const auto& p = get_prop();
        if (p.major == 10 and p.minor == 0)
            return "htcore1000";
        return "native";
    }
};

}  // namespace deep_jit::hpcc
