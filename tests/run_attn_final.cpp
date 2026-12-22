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
  K ks[] = {{"fa2_deepjit",64},{"fa3_deepjit",64},{"fa2_deepjit_128",128}};
  int shapes[][4] = {{1,1024,16,128},{1,2048,16,128},{1,4096,16,128},{1,4096,32,128}};
  for (auto& sh : shapes) {
    int B=sh[0],S=sh[1],H=sh[2],D=sh[3];
    size_t n=(size_t)B*S*H*D;
    void *dq,*dk,*dv,*dout; hcMalloc(&dq,n*2);hcMalloc(&dk,n*2);hcMalloc(&dv,n*2);hcMalloc(&dout,n*2);
    hcMemset(dq,1,n*2); hcMemset(dk,1,n*2); hcMemset(dv,1,n*2);
    float sc=0.088388f;
    for (auto& kk : ks) {
      hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,kk.name)!=hcSuccess){continue;}
      int warps=kk.bm/16;
      void* args[]={&dq,&dk,&dv,&dout,&B,&S,&H,&sc};
      int gridx=S/kk.bm, gridy=B*H;
      hcError_t le=hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
      hcError_t se=hcDeviceSynchronize();
      for(int i=0;i<3;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
      hcDeviceSynchronize();
      auto t0=std::chrono::high_resolution_clock::now();
      for(int i=0;i<8;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,warps*64,1,1,0,nullptr,args,nullptr);
      hcDeviceSynchronize();
      auto t1=std::chrono::high_resolution_clock::now();
      double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/8;
      printf("S=%d H=%d %-16s %.4f ms %.1f TFLOPS launch=%d sync=%d\n", S, H, kk.name, ms, 4.0*B*S*S*H*D/ms/1e9, int(le), int(se));
      fflush(stdout);
    }
    hcFree(dq); hcFree(dk); hcFree(dv); hcFree(dout);
  }
  return 0;
}
