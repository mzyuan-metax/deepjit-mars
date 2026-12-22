import torch, sys, time, importlib
sys.path.insert(0, "/home/test/hcoplib-venv/lib/python3.12/site-packages")
import hctlassEx
from hctlassEx import hctlassExIn

print("=== hctlassEx module dir ===")
print([x for x in dir(hctlassEx) if not x.startswith("_")])
print("=== wrapper methods ===")
w = hctlassEx.hctlassExInternalHandleWrapper()
for m in sorted([x for x in dir(w) if not x.startswith("_")]):
    print(" ", m)

# Try set_kernel_key with various bf16 keys on ScaledGEMM-like path? The wrapper has no direct universal gemm.
# Probe the C-level hctlassExUniversalGemmBasic from python via ctypes.
import ctypes, ctypes.util
lib = ctypes.CDLL("/opt/hpcc/lib/libhctlassEx.so")
print("=== libhctlassEx loaded via ctypes:", lib)
# check exported universal gemm entries and plugin behavior with fp32 C / bf16 A/B
# Build a direct C test in C++ instead (see test_hctlass_bf16.cpp)
