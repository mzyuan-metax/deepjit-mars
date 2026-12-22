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
  unsigned int *din,*dout; hcMalloc((void**)&din,16); hcMalloc((void**)&dout,128*4);
  hcMemcpy(din,MAGIC,16,hcMemcpyHostToDevice);
  const char* names[]={"a_0","a_8","a_16","a_32","a_64","a_80","a_96","a_112","a_128"};
  int offs[]={0,8,16,32,64,80,96,112,128};
  for (int i=0;i<9;++i) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,names[i])!=hcSuccess) continue;
    hcMemset(dout,0,128*4);
    void* args[]={&dout,&din};
    hcModuleLaunchKernel(fn,1,1,1,32,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    unsigned int h[128]; hcMemcpy(h,dout,128*4,hcMemcpyDeviceToHost);
    // find where 0x11111111 landed (uint32 index)
    int idx=-1;
    for(int j=0;j<128;++j) if(h[j]==0x11111111u){ idx=j; break; }
    printf("byteoff=%3d -> magic at uint32 index %d (byte %d) | ", offs[i], idx, idx*4);
    for(int j=0;j<8;++j) printf("%08x ", h[j]);
    printf("\n");
  }
  return 0;
}
