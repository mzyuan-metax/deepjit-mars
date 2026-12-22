#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  std::vector<float> hin(128); for(int i=0;i<128;++i) hin[i]=float(i+1);
  float *din,*dout; hcMalloc((void**)&din,128*4); hcMalloc((void**)&dout,128*4);
  hcMemcpy(din,hin.data(),128*4,hcMemcpyHostToDevice);
  const char* names[]={"p1_0","p1_1","p1_2","p1_4","p1_8","p1_16","p1_32","p1_48","p2_0","p2_16","p2_32"};
  for (auto nm : names) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,nm)!=hcSuccess){printf("%s not found\n",nm);continue;}
    hcMemset(dout,0,128*4);
    void* args[]={&dout,&din};
    hcModuleLaunchKernel(fn,1,1,1,64,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<float> h(128); hcMemcpy(h.data(),dout,128*4,hcMemcpyDeviceToHost);
    int ok0=0,ok1=0; for(int i=0;i<64;++i) if(h[i]==hin[i]) ok0++; for(int i=0;i<64;++i) if(h[64+i]==hin[64+i]) ok1++;
    printf("%-7s stage0=%2d/64 stage1=%2d/64\n",nm,ok0,ok1);
  }
  return 0;
}
