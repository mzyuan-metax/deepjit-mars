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
  std::vector<unsigned short> h((size_t)M*64);
  for(int i=0;i<M*64;++i) h[i]=(unsigned short)i;
  void *din,*dout; hcMalloc(&din,M*64*2); hcMalloc(&dout,M*64*2);
  hcMemcpy(din,h.data(),M*64*2,hcMemcpyHostToDevice);
  struct Case { const char* name; int dst_stride; int src_stride; bool has_arg; };
  Case cs[] = {{"e1",40,32,false},{"e2",32,40,false},{"e3",40,32,false},
               {"e4",40,32,false},{"e5",40,32,false},{"e6",40,32,true}};
  for (auto& cc : cs) {
    hcFunction_t fn; if(hcModuleGetFunction(&fn,mod,cc.name)!=hcSuccess){printf("%s missing\n",cc.name);continue;}
    hcMemset(dout,0,(size_t)M*64*2);
    int stride = cc.dst_stride;
    void* args[]={&din,&dout,&stride};
    hcModuleLaunchKernel(fn,1,1,1,256,1,1,0,nullptr,args,nullptr);
    hcDeviceSynchronize();
    std::vector<unsigned short> out((size_t)M*64); hcMemcpy(out.data(),dout,(size_t)M*64*2,hcMemcpyDeviceToHost);
    int ds = cc.dst_stride, ss = cc.src_stride;
    int wrong=0, first_r=-1, first_c=-1, got=0, exp=0;
    for(int r=0;r<128;++r) for(int c=0;c<32;++c) {
      unsigned short e = h[r*ss + c];
      if(out[r*ds + c] != e) { wrong++; if(first_r<0){first_r=r;first_c=c;got=out[r*ds+c];exp=e;} }
    }
    printf("%-3s dstS=%d srcS=%d wrong=%4d", cc.name, ds, ss, wrong);
    if(first_r>=0) printf(" first=(r%d,c%d) got=%d exp=%d", first_r, first_c, got, exp);
    printf("\n");
  }
  return 0;
}
