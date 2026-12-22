#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  int M=128,K=32,N=128;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)((i%7)+1);
  void *din,*dout; hcMalloc(&din,M*K*2); hcMalloc(&dout,M*K*2);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"copy_test");
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*K); hcMemcpy(out.data(),dout,M*K*2,hcMemcpyDeviceToHost);
  int wrong=0, first=-1;
  for(int i=0;i<M*K;++i) if(out[i]!=h[i]){ if(first<0) first=i; wrong++; }
  printf("wrong=%d first=%d (row=%d,col=%d)\n",wrong,first,first/32,first%32);
  if(first>=0){
    printf("row0 out: "); for(int c=0;c<8;++c) printf("%u ",out[c]); printf("\n");
    printf("row0 in : "); for(int c=0;c<8;++c) printf("%u ",h[c]); printf("\n");
    printf("row1 out: "); for(int c=0;c<8;++c) printf("%u ",out[32+c]); printf("\n");
    printf("row1 in : "); for(int c=0;c<8;++c) printf("%u ",h[32+c]); printf("\n");
  }
  return 0;
}
