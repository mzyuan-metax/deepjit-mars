# deepjit-mars

[中文版](README_CN.md)

## 1. Overview

DeepJIT is a lightweight, header-only C++20 JIT runtime for GPU kernels: it compiles kernel
source at runtime, caches the resulting binaries (memory + shared disk), loads them onto the
device, and launches them with backend-specific options. Upstream targets NVIDIA CUDA and
HUAWEI Ascend. This repository ports it to the **Mars HTHPCC** stack:

1. **HPCC backend** — a new `deep_jit::HPCC` backend: `htcc` compiles `.hpcc` sources to
   `.hcfb` fat binaries, loaded via `hcModuleLoadData`, resolved with `hcModuleGetFunction`,
   launched with `hcModuleLaunchKernel[Ex]`.
2. **BF16 GEMM production path** — DeepGEMM-style shape-specialized JIT dispatch.
3. **Experimental attention kernels** — BF16 flash-attention forward through the same JIT chain.

- Upstream: <https://github.com/deepseek-ai/DeepJIT> (MIT)
- This repo: <https://github.com/mzyuan-metax/deepjit-mars> (MIT, see LICENSE)

### Versions

All branches share the same upstream baseline (DeepJIT main, header-only C++20). The
`v0.1.0`–`v0.1.9` branches are this project's own iteration line (port → GEMM tuning →
attention tuning → consolidation), not upstream tags.

| Branch | Position | Status | Highlights |
|---|---|---|---|
| `main` (default) | Upstream main baseline + Mars adaptation | ✅ Active | Full feature set + functional test suite (`mars/tests/`) |
| `v0.1.0` | Iteration snapshot | ✅ | Initial port: HPCC backend + first GEMM kernels |
| `v0.1.1` | Iteration snapshot | ✅ | First GEMM tuning round + shape specialization |
| `v0.1.2` / `v0.1.3` | Iteration snapshot (branch tips at same commit) | ✅ | Benchmark sync + Python binding |
| `v0.1.4` | Iteration snapshot | ✅ | hcBLAS-normalized benchmarks + TileLang baseline |
| `v0.1.5` | Iteration snapshot | ✅ | DeepGEMM-native comparison + attention kernels |
| `v0.1.6` | Iteration snapshot | ✅ | Docs-only over v0.1.5 |
| `v0.1.7` | Iteration snapshot | ✅ | GEMM tuned to 115 TFLOPS (single-buffer BK=64) |
| `v0.1.8` | Iteration snapshot | ✅ | Attention tuning (register softmax, shape-aware configs) |
| `v0.1.9` | Iteration snapshot (ancestor of current main) | ✅ | Repository layout consolidation |

> Note: branches `v0.1.2` and `v0.1.3` point to the same commit (8dc0029, which is also
> tag `v0.1.3`); remote tag `v0.1.2` points to an earlier commit (e718346, whose diff to
> 8dc0029 includes a code-side change in the Python binding) — "same commit" holds at the
> branch level only. `v0.1.9` (7373a85) is an ancestor commit of the current `main`, which
> has since advanced with documentation-only commits.

## 2. Features

Supported:

- **HPCC backend** — `deep_jit::Runtime<deep_jit::HPCC>`, API-isomorphic with upstream
  CUDA/Ascend backends (compile → cache → load → launch).
- **JIT compilation** — `htcc -x hpcc -fatbc` produces `.hcfb`; supports `-O<level>`,
  `-use-fast-math`, `-g`, extra flags, arch override.
- **Kernel name contract** — kernels exported `extern "C"`; compile tag == function name
  (hc_runtime has no kernel enumeration API).
- **Cache hierarchy** — memory cache + shared disk cache (`cache_v2/<tag>/<digest>/`, atomic
  publish); `DJ_JIT_CACHE_DIR` configures roots; cold compile ~0.5–1.3 s → disk hit ~2 ms →
  memory hit ~50 µs.
- **BF16 GEMM production path** — `examples/deepgemm-cpp/` DeepGEMM-style C++ JIT dispatch
  (square / tall-K / generic specializations) + `kernels/` tuned wmma BF16 GEMM.
- **Python bindings** — `deep_jit.init(root)` + `deep_jit.bf16_gemm_nt(a, b, d)`; serves as
  the `backend='deepjit'` route of the deep-gemm-mars package.
- **Attention (experimental)** — `attention/fa_deepjit.hpcc` BF16 flash-attention forward
  (register softmax); correctness verified, performance below production FA libraries.
- **Toolchain fallbacks** — `{fmt}` instead of `<format>`, dladdr instead of elfutils
  backtrace (both hardened upstream-compatible shims).

Not supported (with reasons):

- **Hardware async-copy GEMM path** — the platform's async copy mis-addresses when target
  shared stride ≠ source global stride (hardware/driver defect); production path uses
  register double-buffering instead. Archived probes: `kernels/archive/`.
- **Cooperative launch** — host-side option exists; device-side cooperative-groups support
  unverified on this stack (tracked as pending investigation).
- **CUDA/Ascend backends** — upstream reference code retained; unusable here (no matching
  hardware/toolchain).
- **JSON attribute mapping, post-compilation Python hooks, PTX/SASS dumps** — upstream
  CUDA-specific surfaces, not implemented for the HPCC backend.

## 3. Functionality

- Embeddable header-only JIT runtime (C++20) for Mars HTHPCC: compile → cache → load →
  launch custom kernels from C++ or via the Python extension.
- DeepGEMM-style BF16 GEMM (A @ B^T, FP32 accumulate) with per-shape JIT specialization;
  also usable through the deep-gemm-mars package (`backend='deepjit'`).
- Experimental BF16 flash-attention forward kernels through the same JIT chain.

Test coverage (real-card, 2026-12-24 batch; details in `mars/reports/`, repro via
`bash mars/tests/run_all.sh`):

- Operators: **8/9 supported (88.9%)** — JIT chain smoke, production GEMM (single export +
  4-way dispatch), Python extension GEMM, attention variants (fa2/fa3/fa2_128); 1 unsupported
  (hardware async-copy path, intentionally cut, reason documented).
- Function APIs: **17/18 supported (94.4%)** — C++ core API (compile/compile_without_load/
  launch/cache_key/lazy init/Kernel::load/device queries/options/launch options/include
  parser/caches), Python extension (init/bf16_gemm_nt), deep_gemm routing contract; 1
  unsupported (generic `get_jit()` exposure, intentionally trimmed), 1 pending investigation
  (cooperative launch, not counted).

## 4. Prompt

```text
Port and verify DeepJIT for Mars HTHPCC: keep the header-only C++20 common layer, add a
deep_jit::HPCC backend (htcc -x hpcc -fatbc -> .hcfb, hcModuleLoadData/GetFunction/
LaunchKernel), kernels exported extern "C" with tag == function name, dynamic shared memory
<= 64 KiB, <= 16 warps, no inline PTX; ship a DeepGEMM-style BF16 GEMM production path and
experimental attention kernels; verify on a real Mars GPU with a one-shot runner under
mars/tests/ (contract / API surface / attention / Python integration), record four-state
coverage lists in mars/reports/, and follow the repo README/AGENTS conventions.
```

Full version and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc
T=/path/to/torch/site-packages/torch

# backend smoke test (also builds run_final_bench / bench_deepgemm_cpp the same way)
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I"$T/include" -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  tests/test_backend.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o /tmp/test_backend
```

Detailed build steps (GEMM benches, Python extension, standalone htcc kernel compile):
[mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verify

```bash
bash mars/tests/run_all.sh    # one-shot: build -> GPU-locked -> all suites -> SUMMARY
```

## 7. Run (Demo)

```python
import os
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")   # before importing torch
import torch, deep_jit
deep_jit.init("<repo>/examples/deepgemm-cpp")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
d = torch.empty(4096, 4096, device="cuda", dtype=torch.bfloat16)
deep_jit.bf16_gemm_nt(a, b, d)   # A @ B^T, BF16 in / FP32 accumulate
```

Demo cases: [mars/samples/README.md](mars/samples/README.md)
(`mars/samples/bf16_gemm_deepjit/run.sh` runs the example above with correctness + TFLOPS
report). C++ embedding and detailed run instructions: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

- **Hardware**: Mars GPU.
- **Software**: HTHPCC SDK ≥ 3.10.2.6 (calibrated on this baseline); matching driver.
- **Host compiler**: g++ with C++20 (11.x tested).

| Dependency | Version | Notes |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6 | `htcc` + `libhcruntime.so` |
| g++ | ≥ 11 (C++20) | host-side build |
| PyTorch (Mars platform build) | 2.13 | Python extension surface only |
| Python | 3.12 | bindings / integration tests |
| [deep-gemm-mars](https://github.com/mzyuan-metax/deep-gemm-mars) | 0.5.1 | host package for the `backend='deepjit'` route |

Dependency file: [mars/DEPS.md](mars/DEPS.md); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release status

- Tags `v0.1.0` – `v0.1.9` (10 releases, iteration history); source distribution
  (header-only — no wheel attachments). See the
  [Releases page](https://github.com/mzyuan-metax/deepjit-mars/releases).
- License: MIT (see LICENSE); upstream DeepJIT is MIT.
- Gitee mirror: <https://gitee.com/mzyuan-metax/deepjit-mars> (code/tags/releases only).

## Disclaimer

The code in this repository is adapted from upstream open-source projects for research and
testing only. Users shall bear all risks including system exceptions, GPU hardware damage,
data loss, etc. The maintainers are not liable for any damages. By using this code, you
agree to this disclaimer. Contact: labelnet@foxmail.com.