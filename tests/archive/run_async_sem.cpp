#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  std::vector<float> hin(64); for(int i=0;i<64;++i) hin[i]=float(i+1);
  float *din,*dout; hcMalloc((void**)&din,64*4); hcMalloc((void**)&dout,64*4);
  hcMemcpy(din,hin.data(),64*4,hcMemcpyHostToDevice);
  const char* names[]={"p0","p1","p2","p3","p4","p5","p6"};
  for (auto nm : names) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,nm)!=hcSuccess){printf("%s not found\n",nm);continue;}
    hcMemset(dout,0,64*4);
    void* args[]={&dout,&din};
    hcError_t le=hcModuleLaunchKernel(fn,1,1,1,64,1,1,0,nullptr,args,nullptr);
    hcError_t se=hcDeviceSynchronize();
    std::vector<float> h(64); hcMemcpy(h.data(),dout,64*4,hcMemcpyDeviceToHost);
    int ok=0; for(int i=0;i<64;++i) if(h[i]==hin[i]) ok++;
    printf("%s launch=%d sync=%d correct=%d/64 first=%g\n",nm,int(le),int(se),ok,h[0]);
  }
  return 0;
}
