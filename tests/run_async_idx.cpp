#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  const int M=128,K=32;
  std::vector<unsigned short> h((size_t)M*K);
  for(int i=0;i<M*K;++i) h[i]=(unsigned short)i;
  void *din,*dout; hcMalloc(&din,M*K*2); hcMalloc(&dout,M*40*2);
  hcMemcpy(din,h.data(),M*K*2,hcMemcpyHostToDevice);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"idx_stride40");
  void* args[]={&din,&dout};
  hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out(M*40); hcMemcpy(out.data(),dout,M*40*2,hcMemcpyDeviceToHost);
  for (int r=0;r<4;++r) {
    printf("row%d raw: ", r);
    for (int c=0;c<12;++c) printf("%5u ", out[r*40+c]);
    printf("\n");
  }
  printf("expected row0: 0 1 2 3 4 5 6 7 8 9 10 11\n");
  printf("expected row1: 32 33 34 35 36 37 38 39 40 41 42 43\n");
  // single row test
  hcMemset(dout,0,40*2);
  hcFunction_t fn2; hcModuleGetFunction(&fn2,mod,"idx_rows");
  void* args2[]={&din,&dout};
  hcModuleLaunchKernel(fn2,1,1,1,64,1,1,0,nullptr,args2,nullptr);
  hcDeviceSynchronize();
  std::vector<unsigned short> out2(40); hcMemcpy(out2.data(),dout,40*2,hcMemcpyDeviceToHost);
  printf("single row: "); for(int c=0;c<12;++c) printf("%u ",out2[c]); printf("\n");
  return 0;
}
