#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
static unsigned short f2bf(float f){ unsigned int u; memcpy(&u,&f,4); return (unsigned short)((u+0x8000u)>>16); }
static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,argv[2]);
  const int BM = atoi(argv[3]), BN = atoi(argv[4]), BK = atoi(argv[5]);
  const int WM = atoi(argv[6]), WN = atoi(argv[7]);
  struct Shape { int M, N, K; };
  Shape shapes[] = {{512,512,512},{1024,1024,1024},{2048,2048,2048},{4096,4096,4096},{8192,8192,8192},{4096,4096,14336},{2048,7168,2048}};
  for (auto& sh : shapes) {
    int M=sh.M, N=sh.N, K=sh.K;
    std::vector<unsigned short> ha((size_t)M*K), hb((size_t)N*K);
    for(int i=0;i<M*K;++i) ha[i]=f2bf((float)((i*37%19)-9)*0.125f);
    for(int i=0;i<N*K;++i) hb[i]=f2bf((float)((i*53%17)-8)*0.125f);
    void *da,*db,*dc; hcMalloc(&da,(size_t)M*K*2); hcMalloc(&db,(size_t)N*K*2); hcMalloc(&dc,(size_t)M*N*2);
    hcMemcpy(da,ha.data(),(size_t)M*K*2,hcMemcpyHostToDevice); hcMemcpy(db,hb.data(),(size_t)N*K*2,hcMemcpyHostToDevice);
    hcStream_t s; hcStreamCreate(&s);
    int warps=(BM/WM)*(BN/WN);
    void* args[]={&da,&db,&dc,&M,&N,&K};
    hcLaunchConfigExtension cfg{}; cfg.gridDimX=(M/BM)*(N/BN); cfg.gridDimY=1; cfg.gridDimZ=1;
    cfg.blockDimX=warps*64; cfg.blockDimY=1; cfg.blockDimZ=1; cfg.hStream=s;
    for(int i=0;i<3;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s);
    // sample correctness
    int mm=3, nn=5, kk=13;
    std::vector<unsigned short> hc((size_t)M*N); hcMemcpy(hc.data(),dc,(size_t)M*N*2,hcMemcpyDeviceToHost);
    double md=0;
    for(int m=0;m<M;m+=97) for(int n=0;n<N;n+=101){
      double ref=0; for(int k=0;k<K;++k) ref += (double)bf2f(ha[(size_t)m*K+k])*(double)bf2f(hb[(size_t)n*K+k]);
      double d=fabs(ref-bf2f(hc[(size_t)m*N+n])); if(d>md) md=d;
    }
    const int it=(M>=4096)?10:20;
    auto t0=std::chrono::high_resolution_clock::now();
    for(int i=0;i<it;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s);
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/it;
    printf("%dx%dx%d %.3f ms %.1f TFLOPS maxdiff=%g\n", M,N,K, ms, 2.0*M*N*K/ms/1e9, md);
    fflush(stdout);
    hcFree(da); hcFree(db); hcFree(dc); hcStreamDestroy(s);
  }
  return 0;
}
