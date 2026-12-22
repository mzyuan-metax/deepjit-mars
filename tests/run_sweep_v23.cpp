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
  struct K { const char* name; int bm; int bn; int bk; int wm; int wn; };
  K ks[] = {
    {"v24_256_128_64_p4_w64x32_g4",256,128,64,64,32},
    {"v24_256_128_64_p8_w64x32_g4",256,128,64,64,32},
    {"v24_256_128_64_p0_w64x32_g4",256,128,64,64,32},
    {"v24_256_128_64_p4_w64x32_g8",256,128,64,64,32},
    {"v24_256_128_64_p4_w64x64_g4",256,128,64,64,64},
    {"v24_256_128_64_p4_w32x64_g4",256,128,64,32,64},
    {"v24_192_128_64_p4_w64x32_g4",192,128,64,64,32},
    {"v24_128_128_64_p4_w64x32_g4",128,128,64,64,32},
    {"v24_128_256_64_p4_w64x64_g4",128,256,64,64,64},
    {"v24_256_256_32_p4_w64x64_g8",256,256,32,64,64},
  };
  int M=4096,N=4096,K=4096;
  std::vector<unsigned short> ha((size_t)M*K), hb((size_t)N*K);
  for(int i=0;i<M*K;++i) ha[i]=f2bf((float)((i*37%19)-9)*0.125f);
  for(int i=0;i<N*K;++i) hb[i]=f2bf((float)((i*53%17)-8)*0.125f);
  void *da,*db,*dc; hcMalloc(&da,(size_t)M*K*2); hcMalloc(&db,(size_t)N*K*2); hcMalloc(&dc,(size_t)M*N*2);
  hcMemcpy(da,ha.data(),(size_t)M*K*2,hcMemcpyHostToDevice); hcMemcpy(db,hb.data(),(size_t)N*K*2,hcMemcpyHostToDevice);
  hcStream_t s; hcStreamCreate(&s);
  for (auto& kk : ks) {
    hcFunction_t fn; hcError_t ge=hcModuleGetFunction(&fn,mod,kk.name);
    if(ge!=hcSuccess){ printf("%s: getfn=%d\n", kk.name,int(ge)); continue; }
    int warps=(kk.bm/kk.wm)*(kk.bn/kk.wn);
    void* args[]={&da,&db,&dc,&M,&N,&K};
    hcLaunchConfigExtension cfg{}; cfg.gridDimX=(M/kk.bm)*(N/kk.bn); cfg.gridDimY=1; cfg.gridDimZ=1;
    cfg.blockDimX=warps*64; cfg.blockDimY=1; cfg.blockDimZ=1; cfg.hStream=s;
    int le=hcModuleLaunchKernelEx(&cfg,fn,args,nullptr); hcError_t se=hcStreamSynchronize(s);
    std::vector<unsigned short> hc((size_t)M*N); hcMemcpy(hc.data(),dc,(size_t)M*N*2,hcMemcpyDeviceToHost);
    double md=0;
    for(int m=0;m<M;m+=37) for(int n=0;n<N;n+=41){
      double ref=0; for(int k=0;k<K;++k) ref += (double)bf2f(ha[(size_t)m*K+k])*(double)bf2f(hb[(size_t)n*K+k]);
      double d=fabs(ref-bf2f(hc[(size_t)m*N+n])); if(d>md) md=d;
    }
    for(int i=0;i<3;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s);
    const int it=10; auto t0=std::chrono::high_resolution_clock::now();
    for(int i=0;i<it;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s); auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/it;
    printf("%-30s launch=%d warps=%2d %.3f ms %.1f TFLOPS maxdiff=%g\n",kk.name,int(le),warps,ms,2.0*M*N*K/ms/1e9,md);
    fflush(stdout);
  }
  return 0;
}
