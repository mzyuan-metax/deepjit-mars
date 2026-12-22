#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
static void run(hcModule_t mod, const char* name, int threads) {
  int M=128,K=32;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)((i%7)+1);
  void *din,*dout; hcMalloc(&din,M*K*2); hcMalloc(&dout,M*K*2);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,name)!=hcSuccess){printf("%s missing\n",name);return;}
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,threads,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*K); hcMemcpy(out.data(),dout,M*K*2,hcMemcpyDeviceToHost);
  int wrong=0, first=-1;
  for(int i=0;i<M*K;++i) if(out[i]!=h[i]){ if(first<0) first=i; wrong++; }
  printf("%-22s thr=%d wrong=%d first=%d (r=%d,c=%d)\n",name,threads,wrong,first,first/32,first%32);
  hcFree(din); hcFree(dout);
}
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  run(mod,"copy_pad0",256);
  run(mod,"copy_pad0",64);
  run(mod,"copy_pad8_nonblock",64);
  run(mod,"copy_pad8_nonblock",256);
  return 0;
}
