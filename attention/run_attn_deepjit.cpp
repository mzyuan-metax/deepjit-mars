#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>

static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }

static void run(const char* name, int B, int S, int H, int D, int bm, int bn) {
    // load module once per call (simple)
    FILE* f = fopen("attn.hcfb", "rb");
    if (!f) { printf("no attn.hcfb\n"); return; }
    fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> buf(sz); fread(buf.data(), 1, sz, f); fclose(f);
    hcModule_t mod; hcModuleLoadData(&mod, buf.data());
    hcFunction_t fn; hcError_t ge = hcModuleGetFunction(&fn, mod, name);
    if (ge != hcSuccess) { printf("%s: getfn=%d\n", name, int(ge)); return; }

    const size_t n = (size_t)B * S * H * D;
    std::vector<unsigned short> hq(n), hk(n), hv(n), ho(n);
    for (size_t i = 0; i < n; ++i) {
        hq[i] = (unsigned short)(((i * 37) % 17) * 0x1000);
        hk[i] = (unsigned short)(((i * 53) % 13) * 0x1000);
        hv[i] = (unsigned short)(((i * 29) % 11) * 0x1000);
    }
    void *dq, *dk, *dv, *dout;
    hcMalloc(&dq, n * 2); hcMalloc(&dk, n * 2); hcMalloc(&dv, n * 2); hcMalloc(&dout, n * 2);
    hcMemcpy(dq, hq.data(), n * 2, hcMemcpyHostToDevice);
    hcMemcpy(dk, hk.data(), n * 2, hcMemcpyHostToDevice);
    hcMemcpy(dv, hv.data(), n * 2, hcMemcpyHostToDevice);
    hcMemset(dout, 0, n * 2);
    float scale = 1.0f / sqrtf((float)D);
    void* args[] = {&dq, &dk, &dv, &dout, &B, &S, &H, &scale};
    int gridx = S / bm, gridy = B * H;
    int warps = bm / 16;
    // use hcModuleLaunchKernelEx-like API through normal launch:
    hcError_t le = hcModuleLaunchKernel(fn, gridx, gridy, 1, warps * 64, 1, 1, 0, nullptr, args, nullptr);
    hcError_t se = hcDeviceSynchronize();
    hcMemcpy(ho.data(), dout, n * 2, hcMemcpyDeviceToHost);

    // CPU reference: row0 of head0 (S x D) softmax attention
    int s0 = 0, h0 = 0, b0 = 0;
    double maxdiff = 0;
    for (int qrow : {0, 1, 33, 64, S - 1}) {
        double* scores = new double[S];
        double mx = -1e300;
        for (int j = 0; j < S; ++j) {
            double dot = 0;
            for (int d = 0; d < D; ++d) {
                float qv = bf2f(hq[(((size_t)b0 * S + qrow) * H + h0) * D + d]);
                float kv = bf2f(hk[(((size_t)b0 * S + j) * H + h0) * D + d]);
                dot += (double)qv * kv;
            }
            scores[j] = dot * scale;
            if (scores[j] > mx) mx = scores[j];
        }
        double sum = 0;
        for (int j = 0; j < S; ++j) { scores[j] = exp(scores[j] - mx); sum += scores[j]; }
        for (int d = 0; d < D; ++d) {
            double ref = 0;
            for (int j = 0; j < S; ++j) {
                float vv = bf2f(hv[(((size_t)b0 * S + j) * H + h0) * D + d]);
                ref += scores[j] / sum * vv;
            }
            double got = bf2f(ho[(((size_t)b0 * S + qrow) * H + h0) * D + d]);
            double diff = fabs(ref - got);
            if (diff > maxdiff) maxdiff = diff;
        }
        delete[] scores;
    }
    // timing
    for (int i = 0; i < 3; ++i)
        hcModuleLaunchKernel(fn, gridx, gridy, 1, warps * 64, 1, 1, 0, nullptr, args, nullptr);
    hcDeviceSynchronize();
    auto t0 = std::chrono::high_resolution_clock::now();
    const int it = 10;
    for (int i = 0; i < it; ++i)
        hcModuleLaunchKernel(fn, gridx, gridy, 1, warps * 64, 1, 1, 0, nullptr, args, nullptr);
    hcDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / it;
    double flops = 4.0 * B * S * S * H * D;
    printf("%-14s B=%d S=%d H=%d D=%d launch=%d sync=%d %.3f ms %.1f TFLOPS maxdiff=%g\n",
           name, B, S, H, D, int(le), int(se), ms, flops / ms / 1e9, maxdiff);
    hcFree(dq); hcFree(dk); hcFree(dv); hcFree(dout);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    run("fa2_deepjit", 1, 1024, 16, 128, 64, 32);
    run("fa3_deepjit", 1, 1024, 16, 128, 64, 32);
    run("fa2_deepjit", 1, 2048, 16, 128, 64, 32);
    run("fa3_deepjit", 1, 2048, 16, 128, 64, 32);
    run("fa2_deepjit", 1, 4096, 16, 128, 64, 32);
    run("fa3_deepjit", 1, 4096, 16, 128, 64, 32);
    return 0;
}
