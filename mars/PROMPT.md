# 完整提示词（PROMPT）

> README「提示词」节的完整版与约束。结构化任务描述，供 agent/人类复现本项目工作流。
> 不命名「技能」；技能口径见 `mars/README.md` 维护技能节。

## 任务：DeepJIT → Mars HTHPCC 移植与验证

### 目标

将上游 DeepJIT（header-only C++20 JIT kernel 编译框架）移植到 Mars HTHPCC 栈：
新增 `deep_jit::HPCC` 后端（htcc 编译 `.hcfb` → hcModuleLoadData 加载 → hcModuleGetFunction
解析 → hcModuleLaunchKernel[Ex] 启动），附带 DeepGEMM 风格 BF16 GEMM 生产路径与注意力
实验 kernel。

### 约束（必须遵守）

1. **kernel 名契约**：kernel 用 `extern "C"` 导出，编译 tag 与函数名一致（hc_runtime 无
   kernel 枚举 API）；多 kernel 源需调用方保证。
2. **硬件约束**：动态 shared memory ≤ 64 KiB（launch 前检查）；warpSize=64（warp mask 用
   64 位）；无内联 PTX；无 `__dp4a`；`__HPCC_ARCH__==1000`；warp 数上限 16。
3. **async copy 禁用**：硬件 async copy（`__builtin_htc_ldg_b128_bsm`）stride 缺陷未修复前
   不用于生产路径；PAD 必须偶数（奇数触发 Memory Violation 0x4）。
4. **编译口径**：`htcc -x hpcc -offload-arch=native -fatbc`；主机侧 g++ C++20；
   纯 C++ 场景 `-DDJ_DISABLE_GIL=1`。
5. **真机纪律**：编译/运行一律在真卡机；`taskset -c 0-7 nice -n 10` 限核降优先级；
   GPU 排队 flock；测毕释放（ht-smi 无残留）；禁 pkill -f。
6. **发布红线**：GPU 型号泛称 Mars GPU；README 禁 SDK 版本号；commit/notes 零版本号零厂商标识。

### 工作流

1. **会话门禁**：加载 mars-hpcc-github / offline-build / audit / deepjit / gpu-specs 技能。
2. **适配**：公共层原样 + HPCC 后端六文件（backend/driver/kernel/device/options/
   stable_torch_utils）+ 工具链回退头（format_compat/exception）。
3. **功能测试**：`mars/tests/run_all.sh` 一键（契约 T / API 面 B / 注意力 A / Python P）；
   四态清单入 `mars/reports/`；runner 改动后必须实跑。
4. **性能**：SDK 自带库同口径基线（hcBLAS/hctlassEx）+ 绝对值 + 优化空间评估入 `mars/PERF.md`。
5. **文档**：README 十节中英双版 + AGENTS.md 八节 + mars/ 目录全套。
6. **审计与发布**：audit.sh 门禁 → Conventional commit → GitHub 全分支 + Gitee 镜像 +
   Projects 回写。

### 验证判据

- JIT 全链：compile→load→launch→verify（vector add out=3.5 精确）；
- GEMM 数值：vs fp32 参考 maxdiff ≤ 0.03125（BF16 精度级）；vs torch BF16 matmul 平台基线
  容差内；
- 缓存层次：冷编译 ~0.6–1.3 s → 磁盘缓存 ~2 ms → 内存缓存 ~50 µs；
- 边界负例：smem>64KiB 拒绝、32 warps 拒绝、错误 tag 抛异常、6 类非法输入契约报错。