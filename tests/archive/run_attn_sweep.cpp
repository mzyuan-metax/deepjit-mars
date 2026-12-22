#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  struct K { const char* name; int bm; };
  K ks[] = {{"attn_64x32",64},{"attn_64x64",64},{"attn_128x32",128},{"attn_128x16",128},{"attn_64x16",64},{"attn_128x64",128}};
  int B=1,S=4096,H=16,D=128;
  size_t n=(size_t)B*S*H*D;
  void *dq,*dk,*dv,*dout; hcMalloc(&dq,n*2);hcMalloc(&dk,n*2);hcMalloc(&dv,n*2);hcMalloc(&dout,n*2);
  hcMemset(dq,1,n*2); hcMemset(dk,1,n*2); hcMemset(dv,1,n*2);
  float sc=0.088388f;
  for (auto& kk : ks) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,kk.name)!=hcSuccess){printf("%s missing\n",kk.name);continue;}
    int warps=kk.bm/16;
    void* args[]={&dq,&dk,&dv,&dout,&B,&S,&H,&sc};
    int gridx=S/kk.bm, gridy=B*H;
    hcError_t le=hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
    hcError_t se=hcDeviceSynchronize();
    for(int i=0;i<3;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    auto t0=std::chrono::high_resolution_clock::now();
    for(int i=0;i<6;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/6;
    printf("%-14s launch=%d sync=%d %.3f ms %.1f TFLOPS\n", kk.name, int(le), int(se), ms, 4.0*B*S*S*H*D/ms/1e9);
    fflush(stdout);
  }
  return 0;
}
