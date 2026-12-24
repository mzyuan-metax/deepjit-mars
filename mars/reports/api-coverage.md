# 函数 API 覆盖清单（api-coverage）

> deepjit-mars 功能测试批次 2026-12-24（main 分支，真机 Mars GPU，HPCC SDK 3.10.2.6）。
> 四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳ / 转支持 ⬆️。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 复现入口：`mars/tests/run_all.sh`（一键）；逐项数据见 `mars/docs/` 与 AGENTS.md §6。

## 覆盖率摘要

- 函数 API：**17/18 支持**（94.4%）；1 不支持（有意裁剪）；1 初判不支持（待深挖，不计入分母）；0 转支持。
- 范围 = 本仓交付面三段：A. C++ header-only 核心 API（`deep_jit` HPCC 后端）；
  B. `deep_jit` Python 扩展（`examples/deepgemm-cpp/csrc/python_api.cpp`）；
  C. `deep-gemm-mars` 集成契约（外部包 `backend='deepjit'` 接入面，本仓提供后端实现）。
- 验证方式：真机 JIT 链 + 数值对拍（fp32 参考 / torch BF16 平台基线）+ 契约负例 + 缓存层次计时。

## A. C++ 核心 API（deep_jit，header-only）

| # | API | 状态 | 验证方式与结果 |
|---|---|---|---|
| 1 | `Runtime<HPCC>::compile(name, source[, options])` | ✅ 支持 | `test_jit_contract.cpp` T1、`test_attention_jit.cpp` A1、`test_api_surface.cpp` B3、全分支 `test_backend`（htcc 编译→hcModuleLoadData→launch→verify） |
| 2 | `Runtime<HPCC>::compile_without_load(name, source[, options])` | ✅ 支持 | B1：`.hcfb` 产物落盘（cache_v2/<tag>/<digest>/）非空 |
| 3 | `Runtime<HPCC>::launch(kernel, options, args...)` | ✅ 支持 | T1/B1/B3/B4 全链 verify（out=3.5 精确）；GEMM/注意力多形状 launch |
| 4 | `Runtime<HPCC>::cache_key(source, options)` | ✅ 支持 | T6（选项覆盖→digest 变化）、B5（tracked header 变更→digest 变化） |
| 5 | `create_lazy_jit<HPCC>(config)`（LazyInit 延迟构造） | ✅ 支持 | B4：首次使用触发构造，compile+launch 全链通过 |
| 6 | `hpcc::Kernel::load(dir, env, name)`（tag==函数名契约） | ✅ 支持 | 正例 A3（同模块按名加载 fa3_deepjit/fa2_deepjit_128）；负例 T2（错误 tag 抛异常） |
| 7 | `hpcc::Device` 查询（get_num_sms/get_num_smem_bytes/get_arch/get_arch_pair） | ✅ 支持 | B2：sms=104、smem_optin=65536（64 KiB）、arch 非空 |
| 8 | `hpcc::CompilerOptions` 覆盖机制（optimize_level/fast_math/with_debug_info/extra_htcc_flags） | ✅ 支持 | T6（fast_math→digest 变化+句柄可用）、B6（extra_htcc_flags `-D...` 与 with_debug_info `-g` 产物可用）；默认 `-O3`+native arch 每次编译均行使；htcc_flags（替换列表）与 extra_htcc_flags 同一 `get_flags()` 传递路径 |
| 9 | `hpcc::LaunchOptions` 运行面（stream/num_smem_bytes/grid_dim/block_dim） | ✅ 支持 | B3（显式 hcStream_t+hcStreamSynchronize）、T4（smem>64KiB host 侧拒绝）、全部 kernel 测试行使 grid/block |
| 10 | `hpcc::LaunchOptions::cooperative`（协作启动属性） | ⏳ 初判不支持（待深挖） | host 侧选项存在（cooperative→hcModuleLaunchKernelEx 路径），但本栈未验证设备端 cooperative-groups grid 同步 kernel 示例；需深挖设备侧支持面后定论（不计入分母） |
| 11 | include 解析器（include_dirs/include_prefixes/digest 敏感/递归跟踪） | ✅ 支持 | B5：tracked header 内容变更→cache_key 变化（runtime 级 header digest 缓存契约：改 header 须重建 runtime）；`<probe/probe.hpp>` 经 Config::include_dirs 解析→编译→launch 通过 |
| 12 | 磁盘缓存 + 内存缓存层次（DJ_JIT_CACHE_DIR/冷-热计时） | ✅ 支持 | T3（mem-cache 同句柄）、T7/runner 两遍：冷编译 620.0 ms → 磁盘缓存 2.1 ms（~295×）；run_final_bench memcache_hit ~66 µs |
| 13 | `python_api.hpp` register_python_api / `get_jit()` | ❌ 不支持 | 有意裁剪：本仓 Python 绑定契约为 `init(root)` + `bf16_gemm_nt(a,b,d)`（生产 GEMM 入口），未暴露上游通用 `get_jit()` 运行时注册机制；非能力缺口，如需通用 runtime 透出可按上游机制扩展 |

## B. deep_jit Python 扩展 API

| # | API | 状态 | 验证方式与结果 |
|---|---|---|---|
| 14 | `deep_jit.init(root)` | ✅ 支持 | P1（5 形状 GEMM 前置初始化）；root 缺失时 bf16_gemm_nt 报错路径 |
| 15 | `deep_jit.bf16_gemm_nt(a, b, d)` | ✅ 支持 | P1：5 形状 vs fp32 参考（maxdiff 0.0624–0.5001，容差内）；P2：6 类非法输入（fp16 dtype/3-D/非连续/K 维失配/D 形状/非对齐 M）全部按契约抛错；P7：vs torch BF16 matmul 平台基线 maxdiff=0.5000（容差 3.61） |

## C. deep-gemm-mars 集成契约（backend='deepjit' 接入面）

| # | API/行为 | 状态 | 验证方式与结果 |
|---|---|---|---|
| 16 | `deep_gemm.bf16_gemm_nt(..., backend='deepjit')` 数值正确 | ✅ 支持 | P4：512³ maxdiff=0.2496（fp32 参考容差内） |
| 17 | `deep_gemm.runtime.resolve_backend('deepjit')` | ✅ 支持 | P3：返回 'deepjit' |
| 18 | `resolve_backend('auto')` 回落语义 | ✅ 支持 | P3：hctlassEx 未安装 → 'torch_bf16'（与 deep-gemm 批次结论一致，本批复验） |
| 19 | 显式 `resolve_backend('hctlassEx')` 报错语义 | ✅ 支持 | P3：hctlassEx 不可用时显式指定抛 RuntimeError（不静默回落） |
| 20 | 不合格形状（M%128≠0 等）静默回落 torch | ✅ 支持 | P5：100×256 形状 maxdiff=0.2353（torch 路径） |

## 初判不支持（⏳，待深挖；不计入覆盖率分母）

| # | 项 | 初判依据 | 疑似原因 | 后续调研方向 |
|---|---|---|---|---|
| 1 | `LaunchOptions::cooperative` 协作启动 | host 侧选项与 hcModuleLaunchKernelEx 路径存在，但无本栈验证过的设备端 cooperative kernel 示例 | 设备端 grid 同步原语在本栈 wmma 路径未验证 | 构造最小 cooperative-groups kernel 探针，验证 hcModuleLaunchKernelEx + 设备同步语义 |

## 不支持清单（❌，原因具体）

| # | 项 | 不支持原因 | 替代/规避 |
|---|---|---|---|
| 1 | `register_python_api` / `get_jit()` 通用运行时透出 | 有意裁剪：本仓绑定契约聚焦生产 GEMM（init + bf16_gemm_nt），未暴露上游通用注册机制 | 需要时按上游 `deep_jit::register_python_api` 机制在消费方扩展中自行注册 |

## 转支持记录（⬆️）

- 无（本批无初判不支持项转正）。

## 备注

- 上游 CUDA/Ascend 后端（`include/deep_jit/backend/{cuda,ascend}/`）为上游参考代码保留，
  在本平台不可用（无对应硬件/工具链）——属框架多后端结构，不计入本清单。
- 命令行接口：本仓无 CLI 入口（header-only 框架 + 库形态），CLI 覆盖类别不适用。
- P6 补充：deep_gemm deepjit 路由 4096³ 最终轮 115.7 TFLOPS（1.188 ms，与 C++ 直调
  115.5 同档——kernel 句柄缓存跨调用生效）；两批次实测范围 71.6–115.7 TFLOPS，
  波动源为共享机 CPU 负载下的 host 侧分发开销，kernel 本身无差距。