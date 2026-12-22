#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  const unsigned int MAGIC[4]={0x11111111u,0x22222222u,0x33333333u,0x44444444u};
  unsigned int *din,*dout; hcMalloc((void**)&din,16); hcMalloc((void**)&dout,2048*4);
  hcMemcpy(din,MAGIC,16,hcMemcpyHostToDevice);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"one_copy");
  int offs[]={0,8,16,24,32,48,64,96,128,256,512,1024,2048,4096};
  for (int o : offs) {
    hcMemset(dout,0,2048*4);
    void* args[]={&din,&dout,&o};
    hcModuleLaunchKernel(fn,1,1,1,128,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<unsigned int> h(2048); hcMemcpy(h.data(),dout,2048*4,hcMemcpyDeviceToHost);
    int idx=-1;
    for(int j=0;j<2048;++j) if(h[j]==0x11111111u){ idx=j; break; }
    printf("dst_byteoff=%5d -> landed at uint32[%d] (byte %d)\n", o, idx, idx*4);
  }
  return 0;
}
