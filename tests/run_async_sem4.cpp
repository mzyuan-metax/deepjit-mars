#include <cstdio>
#include <cstring>
#include <vector>
#include <hc_runtime.h>
int main(int argc, char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  std::vector<float> hin(192); for(int i=0;i<192;++i) hin[i]=float(i+1);
  float *din,*dout; hcMalloc((void**)&din,192*4); hcMalloc((void**)&dout,192*4);
  hcMemcpy(din,hin.data(),192*4,hcMemcpyHostToDevice);
  const char* names[]={"r_0","r_1","r_2","r_3"};
  for (auto nm : names) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,nm)!=hcSuccess){printf("%s not found\n",nm);continue;}
    hcMemset(dout,0,192*4);
    void* args[]={&dout,&din};
    hcModuleLaunchKernel(fn,1,1,1,64,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<float> h(192); hcMemcpy(h.data(),dout,192*4,hcMemcpyDeviceToHost);
    int oks[3]={0,0,0};
    for(int st=0;st<3;++st) for(int i=0;i<64;++i) if(h[st*64+i]==hin[st*64+i]) oks[st]++;
    printf("%-4s stage0=%2d/64 stage1=%2d/64 stage2=%2d/64\n",nm,oks[0],oks[1],oks[2]);
  }
  return 0;
}
