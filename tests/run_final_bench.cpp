#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <deep_jit/backend/hpcc/backend.hpp>

using Runtime = deep_jit::Runtime<deep_jit::HPCC>;
static unsigned short f2bf(float f){ unsigned int u; memcpy(&u,&f,4); return (unsigned short)((u+0x8000u)>>16); }
static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }

int main(){
    setvbuf(stdout,nullptr,_IONBF,0);
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    std::ifstream in("kernels/wmma_dgemm.hpcc");
    std::stringstream ss; ss << in.rdbuf();
    const std::string source = ss.str();
    // Guard against silent drift between the kernel export config and the
    // launch grid hardcoded below.
    if (source.find("bf16_gemm_impl<256, 128, 32") == std::string::npos) {
        std::fprintf(stderr, "wmma_dgemm.hpcc export config changed; update the launch grid in this bench\n");
        return 1;
    }

    auto jit = std::make_shared<Runtime>(deep_jit::Config(root, "DJBENCH"));
    auto c0 = std::chrono::steady_clock::now();
    const auto kernel = jit->compile("bf16_gemm_nt", source);
    auto c1 = std::chrono::steady_clock::now();
    double compile_ms = std::chrono::duration<double,std::milli>(c1-c0).count();
    auto l1 = std::chrono::steady_clock::now();
    const auto cached = jit->compile("bf16_gemm_nt", source);
    auto l2 = std::chrono::steady_clock::now();
    double memcache_us = std::chrono::duration<double,std::micro>(l2-l1).count();
    printf("compile_ms=%.1f memcache_hit_us=%.1f same=%d\n", compile_ms, memcache_us, kernel==cached);

    struct Shape { int M, N, K; };
    Shape shapes[] = {{512,512,512},{1024,1024,1024},{2048,2048,2048},{4096,4096,4096},{8192,8192,8192},{4096,4096,14336}};
    for (auto& s : shapes) {
        int M=s.M, N=s.N, K=s.K;
        std::vector<unsigned short> ha((size_t)M*K), hb((size_t)N*K);
        for (int i=0;i<M*K;++i) ha[i]=f2bf((float)((i*37%19)-9)*0.125f);
        for (int i=0;i<N*K;++i) hb[i]=f2bf((float)((i*53%17)-8)*0.125f);
        void *da,*db,*dc;
        hcMalloc(&da,(size_t)M*K*2); hcMalloc(&db,(size_t)N*K*2); hcMalloc(&dc,(size_t)M*N*2);
        hcMemcpy(da,ha.data(),(size_t)M*K*2,hcMemcpyHostToDevice);
        hcMemcpy(db,hb.data(),(size_t)N*K*2,hcMemcpyHostToDevice);
        hcMemset(dc,0,(size_t)M*N*2);
        deep_jit::hpcc::LaunchOptions lo;
        lo.num_smem_bytes = 0;
        // 1D group-M swizzle grid for the wmma_dgemm.hpcc export
        // bf16_gemm_impl<256, 128, 32, 4, 64, 32, 4>: (M/256)*(N/128) CTAs,
        // 16 warps = 1024 threads. Keep in sync with the kernel export.
        lo.grid_dim = dim3((M/256)*(N/128), 1, 1);
        lo.block_dim = dim3(1024, 1, 1);
        for (int i=0;i<3;++i) jit->launch(kernel, lo, da, db, dc, M, N, K);
        hcDeviceSynchronize();
        std::vector<unsigned short> hc((size_t)M*N);
        hcMemcpy(hc.data(), dc, (size_t)M*N*2, hcMemcpyDeviceToHost);
        double maxdiff=0;
        for (int m=0;m<M;m+=37) for (int n=0;n<N;n+=41) {
            double ref=0;
            for (int k=0;k<K;++k) ref += (double)bf2f(ha[(size_t)m*K+k])*(double)bf2f(hb[(size_t)n*K+k]);
            double d=fabs(ref-bf2f(hc[(size_t)m*N+n])); if (d>maxdiff) maxdiff=d;
        }
        const int iters = (M>=4096)?10:20;
        auto a0=std::chrono::high_resolution_clock::now();
        for (int i=0;i<iters;++i) jit->launch(kernel, lo, da, db, dc, M, N, K);
        hcDeviceSynchronize();
        auto a1=std::chrono::high_resolution_clock::now();
        double ms=std::chrono::duration<double,std::milli>(a1-a0).count()/iters;
        printf("%dx%dx%d %.3f ms %.1f TFLOPS maxdiff=%g\n", M,N,K,ms, 2.0*M*N*K/(ms*1e-3)/1e12, maxdiff);
        fflush(stdout);
        hcFree(da); hcFree(db); hcFree(dc);
    }
    // launch overhead of DeepJIT path
    hcStream_t st; hcStreamCreate(&st);
    int M=256,N=128,K=32; // tiny (minimum valid shape for the 256x128 export)
    void *da,*db,*dc; hcMalloc(&da,(size_t)M*K*2); hcMalloc(&db,(size_t)N*K*2); hcMalloc(&dc,(size_t)M*N*2);
    hcMemset(da,0,(size_t)M*K*2); hcMemset(db,0,(size_t)N*K*2); hcMemset(dc,0,(size_t)M*N*2);
    deep_jit::hpcc::LaunchOptions lo; lo.num_smem_bytes=0; lo.grid_dim=dim3(1,1,1); lo.block_dim=dim3(1024,1,1);
    for (int i=0;i<50;++i) jit->launch(kernel, lo, da, db, dc, M, N, K);
    hcStreamSynchronize(st);
    const int R=7,NI=5000; std::vector<double> sv;
    for (int r=0;r<R;++r) {
        auto t0=std::chrono::steady_clock::now();
        for (int i=0;i<NI;++i) jit->launch(kernel, lo, da, db, dc, M, N, K);
        auto t1=std::chrono::steady_clock::now();
        hcStreamSynchronize(st);
        sv.push_back(std::chrono::duration<double,std::micro>(t1-t0).count()/NI);
    }
    std::sort(sv.begin(), sv.end());
    printf("deepjit_launch_us_median=%.3f\n", sv[R/2]);
    return 0;
}
