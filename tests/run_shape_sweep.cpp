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
  struct K { const char* name; int bm; int bn; int wm; int wn; };
  K ks[] = {
    {"v19_256_128_32_p4_w64x32_g2",256,128,64,32},
    {"v19_256_128_32_p4_w64x32_g4_b",256,128,64,32},
    {"v19_256_128_32_p4_w64x32_g6",256,128,64,32},
    {"v19_256_128_32_p4_w64x32_g8",256,128,64,32},
    {"v19_256_128_32_p4_w64x32_g32",256,128,64,32},
    {"v16_256_128_32_p4_w32x128_u1",256,128,32,128},
    {"v16_128_256_32_p4_w64x64_u1",128,256,64,64},
  };
  int M=atoi(argv[2]), N=atoi(argv[3]), Kk=atoi(argv[4]);
  std::vector<unsigned short> ha((size_t)M*Kk), hb((size_t)N*Kk);
  for(int i=0;i<M*Kk;++i) ha[i]=f2bf((float)((i*37%19)-9)*0.125f);
  for(int i=0;i<N*Kk;++i) hb[i]=f2bf((float)((i*53%17)-8)*0.125f);
  void *da,*db,*dc; hcMalloc(&da,(size_t)M*Kk*2); hcMalloc(&db,(size_t)N*Kk*2); hcMalloc(&dc,(size_t)M*N*2);
  hcMemcpy(da,ha.data(),(size_t)M*Kk*2,hcMemcpyHostToDevice); hcMemcpy(db,hb.data(),(size_t)N*Kk*2,hcMemcpyHostToDevice);
  hcStream_t s; hcStreamCreate(&s);
  for (auto& kk : ks) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,kk.name)!=hcSuccess){printf("%s missing\n",kk.name);continue;}
    int warps=(kk.bm/kk.wm)*(kk.bn/kk.wn);
    void* args[]={&da,&db,&dc,&M,&N,&Kk};
    hcLaunchConfigExtension cfg{}; cfg.gridDimX=(M/kk.bm)*(N/kk.bn); cfg.gridDimY=1; cfg.gridDimZ=1;
    cfg.blockDimX=warps*64; cfg.blockDimY=1; cfg.blockDimZ=1; cfg.hStream=s;
    for(int i=0;i<2;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s);
    const int it=6;
    auto t0=std::chrono::high_resolution_clock::now();
    for(int i=0;i<it;++i) hcModuleLaunchKernelEx(&cfg,fn,args,nullptr);
    hcStreamSynchronize(s);
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/it;
    printf("%dx%dx%d %-30s %.3f ms %.1f TFLOPS\n", M,N,Kk, kk.name, ms, 2.0*M*N*Kk/ms/1e9);
    fflush(stdout);
  }
  return 0;
}
