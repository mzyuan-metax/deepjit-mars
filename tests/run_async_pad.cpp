#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  int M=128,K=32;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)((i%7)+1);
  void *din,*dout; unsigned long long* daddr;
  hcMalloc(&din,M*K*2); hcMalloc(&dout,M*40*2); hcMalloc((void**)&daddr,8);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"pad_dump");
  void* args[]={&din,&dout,&daddr};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*40); hcMemcpy(out.data(),dout,M*40*2,hcMemcpyDeviceToHost);
  unsigned long long sa=0; hcMemcpy(&sa,daddr,8,hcMemcpyDeviceToHost);
  printf("smem base addr=0x%llx (mod16=%llu)\n", sa, sa%16);
  int wrong=0, first=-1;
  for(int r=0;r<M;++r) for(int c=0;c<32;++c) {
    int e = r*40 + c;
    if (out[e] != h[r*32+c]) { if(first<0) first=e; wrong++; }
  }
  printf("pad-raw wrong=%d first=%d (r=%d,c=%d)\n", wrong, first, first/40, first%40);
  if(first>=0){
    for (int r=0;r<3;++r){ printf("row%d out: ",r); for(int c=0;c<12;++c) printf("%u ", out[r*40+c]); printf("\n"); }
    for (int r=0;r<3;++r){ printf("row%d exp: ",r); for(int c=0;c<12;++c) printf("%u ", h[r*32+c]); printf("\n"); }
    printf("row1 out raw idx 40..51: "); for(int i=40;i<52;++i) printf("%u ", out[i]); printf("\n");
  }
  return 0;
}
