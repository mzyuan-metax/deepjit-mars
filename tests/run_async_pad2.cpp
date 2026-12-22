#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
static void check(hcModule_t mod, const char* name, int pad, int threads){
  const int M=128,K=32, stride=K+pad;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)((i%7)+1);
  void *din,*dout; hcMalloc(&din,M*K*2); hcMalloc(&dout,M*stride*2);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,name)!=hcSuccess){printf("%s missing\n",name);return;}
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,threads,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*stride); hcMemcpy(out.data(),dout,M*stride*2,hcMemcpyDeviceToHost);
  int wrong=0, first=-1;
  for(int r=0;r<M;++r) for(int c=0;c<K;++c) if(out[r*stride+c]!=h[r*K+c]){ wrong++; if(first<0) first=r*1000+c; }
  printf("%-14s pad=%d thr=%d wrong=%d first(r,c)=%d,%d | row1: ",name,pad,threads,wrong,first/1000,first%1000);
  for(int c=0;c<10;++c) printf("%u ",out[1*stride+c]);
  printf("| exp: "); for(int c=0;c<10;++c) printf("%u ",h[32+c]); printf("\n");
  hcFree(din); hcFree(dout);
}
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  check(mod,"pad_rowsync",8,256);
  check(mod,"pad_chunks",8,256);
  check(mod,"pad4_chunks",4,256);
  return 0;
}
