#include <cstdio>
#include <chrono>
#include <vector>
#include <hc_runtime.h>
int main(){
  setvbuf(stdout,nullptr,_IONBF,0);
  FILE* f=fopen("attn_cost.hcfb","rb"); fseek(f,0,SEEK_END); size_t sz=ftell(f); fseek(f,0,SEEK_SET);
  std::vector<char> buf(sz); if(fread(buf.data(),1,sz,f)!=(size_t)sz) return 2; fclose(f);
  hcModule_t mod; hcModuleLoadData(&mod,buf.data());
  float* d; hcMalloc((void**)&d, 4096);
  struct Case { const char* name; int grid; int block; int iters; double unit; };
  Case cs[] = {
    {"exp_bench", 104, 256, 1000, 1.0},
    {"exp2_bench", 104, 256, 1000, 1.0},
    {"mma_bench", 104, 64, 10000, 1.0},
  };
  for (auto& c : cs) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,c.name)!=hcSuccess){printf("%s missing\n",c.name);continue;}
    void* args[]={&d,&c.iters};
    hcModuleLaunchKernel(fn,c.grid,1,1,c.block,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    auto t0=std::chrono::high_resolution_clock::now();
    hcModuleLaunchKernel(fn,c.grid,1,1,c.block,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    double ops = (double)c.grid * c.block * c.iters;
    printf("%-12s %.3f ms  %.2f %s/thread-ns\n", c.name, ms, ops/(ms*1e6), c.name[0]=='m'?"MMA":"exp");
  }
  // compare with a baseline simple kernel to measure launch+dispatch overhead
  return 0;
}
