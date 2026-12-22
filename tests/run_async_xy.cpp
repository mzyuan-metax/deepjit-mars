#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  std::vector<unsigned short> h(2048); for(int i=0;i<2048;++i) h[i]=(unsigned short)i;
  void *din,*dout; hcMalloc(&din,2048*2); hcMalloc(&dout,64*2);
  hcMemcpy(din,h.data(),2048*2,hcMemcpyHostToDevice);
  hcFunction_t fn; hcModuleGetFunction(&fn,mod,"copy_xy");
  int cases[][2]={{0,0},{8,0},{0,8},{8,8},{16,0},{0,16},{16,16},{40,32},{32,40},{48,16},{16,48}};
  for (auto& c : cases) {
    int doff=c[0], soff=c[1];
    hcMemset(dout,0xAB,64*2);
    void* args[]={&din,&dout,&doff,&soff};
    hcModuleLaunchKernel(fn,1,1,1,128,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<unsigned short> out(64); hcMemcpy(out.data(),dout,64*2,hcMemcpyDeviceToHost);
    int found=-1;
    for(int i=0;i<64;++i) if(out[i]==(unsigned short)soff){ found=i; break; }
    printf("doff=%3d soff=%3d -> found at %3d | first8: ",doff,soff,found);
    for(int i=0;i<8;++i) printf("%u ",out[i]);
    printf("\n");
  }
  return 0;
}
