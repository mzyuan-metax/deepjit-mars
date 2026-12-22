// Compile-time check that every DeepJIT backend header builds on the Mars
// toolchain (g++ 11, no <format>, no elfutils).
#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/backend/cuda/backend.hpp>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/python_api.hpp>

int main() { return 0; }
