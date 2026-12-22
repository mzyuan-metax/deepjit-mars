// Python binding for the DeepGEMM-style DeepJIT HPCC path.
//
// Exposes module `deep_jit`:
//   - deep_jit.bf16_gemm_nt(a, b, d)  -> A @ B^T (BF16, MxN, FP32 accum)
//   - deep_jit.init(root)             -> set the kernel source root
//
// a: (M, K) bf16 contiguous CUDA, b: (N, K) bf16 contiguous CUDA,
// d: (M, N) bf16 contiguous CUDA (output, preallocated).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <filesystem>
#include <memory>
#include <string>

#include "runtime/jit.hpp"
#include "jit_kernels/impls/bf16_gemm.hpp"

namespace {

std::string g_root;

void ensure_init() {
    static bool done = false;
    if (!done) {
        if (g_root.empty()) {
            // <repo>/examples/deepgemm-cpp/csrc/python_api.cpp -> repo root
            g_root = std::filesystem::current_path().string();
        }
        deep_gemm::init_jit(g_root);
        done = true;
    }
}

void init_python(const std::string& root) {
    g_root = std::filesystem::absolute(root).string();
}

void bf16_gemm_nt(torch::Tensor a, torch::Tensor b, torch::Tensor d) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && d.is_cuda(), "bf16_gemm_nt: tensors must be on device");
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 &&
                b.scalar_type() == torch::kBFloat16 &&
                d.scalar_type() == torch::kBFloat16,
                "bf16_gemm_nt: BF16 tensors required");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && d.dim() == 2, "bf16_gemm_nt: 2-D tensors required");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && d.is_contiguous(),
                "bf16_gemm_nt: contiguous tensors required");
    const int m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(b.size(0));
    TORCH_CHECK(b.size(1) == k, "bf16_gemm_nt: A and B K dims differ");
    TORCH_CHECK(d.size(0) == m && d.size(1) == n, "bf16_gemm_nt: D shape must be (M, N)");
    TORCH_CHECK(m % 128 == 0 && n % 128 == 0 && k % 32 == 0,
                "bf16_gemm_nt: M/N multiple of 128 and K multiple of 32 required");
    ensure_init();
    deep_gemm::bf16_gemm_nt(a.data_ptr(), b.data_ptr(), d.data_ptr(), m, n, k);
}

}  // namespace

PYBIND11_MODULE(deep_jit, m) {
    m.def("init", &init_python, "Set kernel source root directory");
    m.def("bf16_gemm_nt", &bf16_gemm_nt, "BF16 GEMM (A @ B^T) via the DeepJIT HPCC backend");
}
