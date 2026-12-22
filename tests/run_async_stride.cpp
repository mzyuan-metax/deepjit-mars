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
  hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,name)!=hcSuccess){printf("%s missing\n",name);return;}
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*stride); hcMemcpy(out.data(),dout,M*stride*2,hcMemcpyDeviceToHost);
  int wrong=0, firstr=-1, firstc=-1;
  for(int r=0;r<M;++r) for(int c=0;c<K;++c) if(out[r*stride+c]!=h[r*K+c]){ wrong++; if(firstr<0){firstr=r;firstc=c;} }
  printf("%-5s stride=%d (%d B) wrong=%d first=(%d,%d)\n",name,stride,stride*2,wrong,firstr,firstc);
  hcFree(din); hcFree(dout);
}
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  check(mod,"s_32",32); check(mod,"s_34",34); check(mod,"s_36",36);
  check(mod,"s_40",40); check(mod,"s_48",48); check(mod,"s_64",64);
  return 0;
}
