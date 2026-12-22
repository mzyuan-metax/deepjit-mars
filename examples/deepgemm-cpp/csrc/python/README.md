# deep_jit Python extension

Build (Mars, inside the torch environment):

```bash
T=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'include'))")
L=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 -shared -fPIC \
  -I<deepjit-mars>/include -I<deepgemm-cpp>/csrc -I$T -I$T/torch/csrc/api/include \
  -I/opt/conda/include/python3.12 -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
  python_api.cpp \
  -L$L -Wl,-rpath,$L -L/opt/hpcc/lib -Wl,-rpath,/opt/hpcc/lib \
  -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python \
  -l:libhcruntime.so -ldl -lpthread \
  -o deep_jit$(python3-config --extension-suffix 2>/dev/null || echo .so)
```

Then `import deep_jit; deep_jit.init('<repo root>'); deep_jit.bf16_gemm_nt(a, b, d)`.
