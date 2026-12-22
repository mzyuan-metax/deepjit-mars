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
  for (const char* nm : {"f1","f2","f3","f4"}) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,nm)!=hcSuccess){printf("%s missing\n",nm);continue;}
    hcMemset(dout,0,M*40*2);
    void* args[]={&din,&dout};
    hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<unsigned short> out(M*40); hcMemcpy(out.data(),dout,M*40*2,hcMemcpyDeviceToHost);
    int wrong=0; for(int r=0;r<M;++r) for(int c=0;c<K;++c) if(out[r*40+c]!=h[r*K+c]) wrong++;
    printf("%-4s wrong=%4d | row1 40..43: %u %u %u %u | exp 32..35: %u %u %u %u\n", nm, wrong,
           out[40],out[41],out[42],out[43], h[32],h[33],h[34],h[35]);
  }
  return 0;
}
