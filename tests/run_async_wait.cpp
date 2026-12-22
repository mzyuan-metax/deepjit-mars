#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
static void check(hcModule_t mod, const char* name, int stride){
  const int M=128,K=32;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)((i%7)+1);
  void *din,*dout; hcMalloc(&din,M*K*2); hcMalloc(&dout,M*stride*2);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,name)!=hcSuccess){return;}
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*stride); hcMemcpy(out.data(),dout,M*stride*2,hcMemcpyDeviceToHost);
  int wrong=0; for(int r=0;r<M;++r) for(int c=0;c<K;++c) if(out[r*stride+c]!=h[r*K+c]) wrong++;
  printf("%-5s stride=%d wrong=%d\n",name,stride,wrong);
  hcFree(din); hcFree(dout);
}
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  const char* pn[]={"p_0","p_1","p_2","p_3","p_4","p_5","p_6","p_7"};
  for (auto n : pn) check(mod,n,40);
  check(mod,"c_0",32); check(mod,"c_1",32);
  return 0;
}
