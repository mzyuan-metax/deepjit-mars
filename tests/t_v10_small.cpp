#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <hc_runtime.h>
static unsigned short f2bf(float f){ unsigned int u; memcpy(&u,&f,4); return (unsigned short)((u+0x8000u)>>16); }
static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  int M=128,N=128,K=32;
  std::vector<unsigned short> ha(M*K), hb(N*K);
  for(int i=0;i<M*K;++i) ha[i]=f2bf(float((i%7)-3)*0.25f);
  for(int i=0;i<N*K;++i) hb[i]=f2bf(float((i%5)-2)*0.25f);
  void *da,*db,*dc; hcMalloc(&da,M*K*2); hcMalloc(&db,N*K*2); hcMalloc(&dc,M*N*2);
  hcMemcpy(da,ha.data(),M*K*2,hcMemcpyHostToDevice); hcMemcpy(db,hb.data(),N*K*2,hcMemcpyHostToDevice);
  hcMemset(dc,0,M*N*2);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"v10b_128_128_32_w64x64_s2");
  void* args[]={&da,&db,&dc,&M,&N,&K};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcError_t se=hcDeviceSynchronize();
  std::vector<unsigned short> hc(M*N); hcMemcpy(hc.data(),dc,M*N*2,hcMemcpyDeviceToHost);
  printf("sync=%d\n",int(se));
  for(int m=0;m<4;++m){
    for(int n=0;n<4;++n) printf("%7.3f ", bf2f(hc[m*N+n]));
    double ref=0; for(int k=0;k<K;++k) ref += (double)bf2f(ha[m*K+k])*(double)bf2f(hb[0*K+k]);
    printf(" | ref(m,0)=%.3f\n", ref);
  }
  // full error count
  int wrong=0; double md=0;
  for(int m=0;m<M;m+=7) for(int n=0;n<N;n+=7){
    double ref=0; for(int k=0;k<K;++k) ref += (double)bf2f(ha[m*K+k])*(double)bf2f(hb[n*K+k]);
    double d=fabs(ref-bf2f(hc[m*N+n])); if(d>1.0) wrong++; if(d>md) md=d;
  }
  printf("wrong=%d maxdiff=%g\n",wrong,md);
  return 0;
}
