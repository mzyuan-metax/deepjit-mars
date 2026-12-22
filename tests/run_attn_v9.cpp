#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <hc_runtime.h>
static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  struct K { const char* name; int bm; int warps; };
  K ks[] = {{"fa2_deepjit",64,4},{"fa3_deepjit",64,4},{"fa2_deepjit_128",128,8}};
  for (int S : {1024, 2048, 4096}) {
    int B=1,H=16,D=128;
    size_t n=(size_t)B*S*H*D;
    std::vector<unsigned short> hq(n),hk(n),hv(n),ho(n);
    for(size_t i=0;i<n;++i){hq[i]=(unsigned short)(((i*37)%17)*0x1000); hk[i]=(unsigned short)(((i*53)%13)*0x1000); hv[i]=(unsigned short)(((i*29)%11)*0x1000);}
    void *dq,*dk,*dv,*dout; hcMalloc(&dq,n*2);hcMalloc(&dk,n*2);hcMalloc(&dv,n*2);hcMalloc(&dout,n*2);
    hcMemcpy(dq,hq.data(),n*2,hcMemcpyHostToDevice); hcMemcpy(dk,hk.data(),n*2,hcMemcpyHostToDevice); hcMemcpy(dv,hv.data(),n*2,hcMemcpyHostToDevice);
    float scale=1.0f/sqrtf(128.0f);
    for (auto& kk : ks) {
      hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,kk.name)!=hcSuccess){printf("%s missing\n",kk.name);continue;}
      hcMemset(dout,0,n*2);
      void* args[]={&dq,&dk,&dv,&dout,&B,&S,&H,&scale};
      int gridx=S/kk.bm, gridy=B*H;
      hcModuleLaunchKernel(fn,gridx,gridy,1,kk.warps*64,1,1,0,nullptr,args,nullptr);
      hcDeviceSynchronize();
      // check one row
      hcMemcpy(ho.data(),dout,n*2,hcMemcpyDeviceToHost);
      int qrow=17;
      std::vector<float> scores(S);
      float mx=-1e30f;
      for(int j=0;j<S;++j){double dot=0; for(int d=0;d<D;++d) dot += (double)bf2f(hq[((size_t)qrow*H)*D+d])*bf2f(hk[((size_t)j*H)*D+d]); scores[j]=dot*scale; if(scores[j]>mx) mx=scores[j];}
      double sum=0; for(int j=0;j<S;++j){scores[j]=expf(scores[j]-mx); sum+=scores[j];}
      double md=0;
      for(int d=0;d<D;++d){double ref=0; for(int j=0;j<S;++j) ref+=scores[j]/sum*bf2f(hv[((size_t)j*H)*D+d]); double df=fabs(ref-bf2f(ho[((size_t)qrow*H)*D+d])); if(df>md) md=df;}
      for(int i=0;i<3;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,kk.warps*64,1,1,0,nullptr,args,nullptr);
      hcDeviceSynchronize();
      auto t0=std::chrono::high_resolution_clock::now();
      const int it=8;
      for(int i=0;i<it;++i) hcModuleLaunchKernel(fn,gridx,gridy,1,kk.warps*64,1,1,0,nullptr,args,nullptr);
      hcDeviceSynchronize();
      auto t1=std::chrono::high_resolution_clock::now();
      double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/it;
      printf("S=%d %-16s %.3f ms %.1f TFLOPS maxdiff=%g\n", S, kk.name, ms, 4.0*B*S*S*H*D/ms/1e9, md);
      fflush(stdout);
    }
    hcFree(dq); hcFree(dk); hcFree(dv); hcFree(dout);
  }
  return 0;
}
