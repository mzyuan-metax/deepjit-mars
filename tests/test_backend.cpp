#include <cstdio>
#include <cmath>
#include <vector>
#include <deep_jit/backend/hpcc/backend.hpp>

using Runtime = deep_jit::Runtime<deep_jit::HPCC>;

int main() {
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    auto jit = std::make_shared<Runtime>(deep_jit::Config(root, "DGTEST"));
    const char* src = R"(
extern "C" __global__ void test_add(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 2.0f;
}
)";
    const auto kernel = jit->compile("test_add", src);
    std::printf("compiled: kernel=%p cache_digest_loaded\n", (void*)kernel.get());

    std::vector<float> in(1024, 1.5f), out(1024, 0.0f);
    float *d_in = nullptr, *d_out = nullptr;
    hcMalloc((void**)&d_in, in.size() * sizeof(float));
    hcMalloc((void**)&d_out, out.size() * sizeof(float));
    hcMemcpy(d_in, in.data(), in.size() * sizeof(float), hcMemcpyHostToDevice);
    hcMemset(d_out, 0, out.size() * sizeof(float));

    jit->launch(kernel, {
        .num_smem_bytes = 0,
        .grid_dim = dim3(1024 / 256, 1, 1),
        .block_dim = dim3(256, 1, 1),
    }, d_out, d_in, 1024);
    hcDeviceSynchronize();
    hcMemcpy(out.data(), d_out, out.size() * sizeof(float), hcMemcpyDeviceToHost);
    bool ok = true;
    for (auto v : out) if (std::fabs(v - 3.5f) > 1e-5f) ok = false;
    std::printf("verify: %s (out[0]=%.2f)\n", ok ? "PASS" : "FAIL", out[0]);

    const auto kernel2 = jit->compile("test_add", src);
    std::printf("mem-cache reuse: %s\n", kernel == kernel2 ? "PASS" : "FAIL");

    hcFree(d_in); hcFree(d_out);
    return ok ? 0 : 1;
}
