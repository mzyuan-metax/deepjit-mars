#!/usr/bin/env bash
# run_all.sh — deepjit-mars 一键功能测试 runner（Mars HTHPCC 真卡）
#
# 用法:
#   bash mars/tests/run_all.sh
#
# 条件（不满足的对应用例 SKIP/说明，不算 FAIL）:
#   * Mars HTHPCC 真卡机：htcc（HPCC_PATH 或 /opt/hpcc）、hc_runtime、g++ (C++20)
#   * GPU：默认 GPU1（CUDA_VISIBLE_DEVICES=1）+ flock 锁（GPU_LOCK，默认
#     /home/test/.gpu-test.lock）；整个 GPU 段持锁排队，构建在锁外
#   * torch：TORCH_PREFIX 指向 torch 包目录（C++ 测试头/库 + Python 集成测试）
#   * Python 集成测试需 venv 内有 deep_jit 扩展 + deep_gemm 包；缺失自动 SKIP
#   * 编译限核降优先级：taskset -c 0-7 nice -n 10
#
# 产物: $OUT（默认 /tmp/deepjit-mars-tests-<时间戳>）下构建日志 + 各测试原始输出
# 退出码: 0 = 全过（含允许 SKIP）; 1 = 有 FAIL
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${OUT:-/tmp/deepjit-mars-tests-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
GPU_LOCK="${GPU_LOCK:-/home/test/.gpu-test.lock}"
TASKSET="${TASKSET:-taskset -c 0-7 nice -n 10}"
# torch 包目录（自动探测常见位置；可 TORCH_PREFIX=... 覆盖）
if [ -z "${TORCH_PREFIX:-}" ]; then
    for cand in \
        /home/test/fa-venv/lib/python3.12/site-packages/torch \
        /opt/conda/lib/python3.12/site-packages/torch; do
        if [ -d "$cand" ]; then TORCH_PREFIX="$cand"; break; fi
    done
fi
# Python 解释器（集成测试用；可 VENV_PY=... 覆盖）
if [ -z "${VENV_PY:-}" ]; then
    for cand in /home/test/venv-deepjit-func/bin/python /home/test/fa-venv/bin/python; do
        if [ -x "$cand" ]; then VENV_PY="$cand"; break; fi
    done
fi

BUILD="$OUT/build"
mkdir -p "$BUILD"
FAILS=0
note() { printf '%s\n' "$*"; }
run_case() { # run_case <name> <log> <cmd...>
    local name="$1" log="$2"; shift 2
    note "== RUN $name =="
    if "$@" >"$log" 2>&1; then
        note "   rc=0 OK ($log)"
    else
        local rc=$?
        note "   rc=$rc FAIL ($log)"; tail -5 "$log" | sed 's/^/   | /'
        FAILS=$((FAILS + 1))
    fi
}
count_fails_in_log() { grep -c '^\[FAIL\]' "$1" 2>/dev/null || true; }

# ---------------------------------------------------------------- builds ----
build_cpp() { # build_cpp <src> <out> <extra -I...>
    local src="$1" out="$2"; shift 2
    local T="$TORCH_PREFIX"
    # shellcheck disable=SC2086
    $TASKSET g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
        -I"$REPO/include" "$@" -I"$T/include" -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
        "$REPO/$src" \
        -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
        -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
        -o "$out"
}

if [ -n "$TORCH_PREFIX" ] && [ -d "$TORCH_PREFIX" ]; then
    note "== BUILD (TORCH_PREFIX=$TORCH_PREFIX) =="
    build_cpp tests/test_backend.cpp "$BUILD/test_backend" >"$OUT/build_test_backend.log" 2>&1 \
        && note "   test_backend OK" || { note "   test_backend BUILD FAIL"; tail -3 "$OUT/build_test_backend.log"; FAILS=$((FAILS+1)); }
    build_cpp tests/run_final_bench.cpp "$BUILD/run_final_bench" >"$OUT/build_run_final_bench.log" 2>&1 \
        && note "   run_final_bench OK" || { note "   run_final_bench BUILD FAIL"; tail -3 "$OUT/build_run_final_bench.log"; FAILS=$((FAILS+1)); }
    build_cpp examples/deepgemm-cpp/tests/bench_deepgemm_cpp.cpp "$BUILD/bench_deepgemm_cpp" \
        -I"$REPO/examples/deepgemm-cpp/include" >"$OUT/build_bench_deepgemm_cpp.log" 2>&1 \
        && note "   bench_deepgemm_cpp OK" || { note "   bench_deepgemm_cpp BUILD FAIL"; tail -3 "$OUT/build_bench_deepgemm_cpp.log"; FAILS=$((FAILS+1)); }
    build_cpp mars/tests/test_jit_contract.cpp "$BUILD/test_jit_contract" >"$OUT/build_test_jit_contract.log" 2>&1 \
        && note "   test_jit_contract OK" || { note "   test_jit_contract BUILD FAIL"; tail -3 "$OUT/build_test_jit_contract.log"; FAILS=$((FAILS+1)); }
    build_cpp mars/tests/test_attention_jit.cpp "$BUILD/test_attention_jit" >"$OUT/build_test_attention_jit.log" 2>&1 \
        && note "   test_attention_jit OK" || { note "   test_attention_jit BUILD FAIL"; tail -3 "$OUT/build_test_attention_jit.log"; FAILS=$((FAILS+1)); }
    build_cpp mars/tests/test_api_surface.cpp "$BUILD/test_api_surface" >"$OUT/build_test_api_surface.log" 2>&1 \
        && note "   test_api_surface OK" || { note "   test_api_surface BUILD FAIL"; tail -3 "$OUT/build_test_api_surface.log"; FAILS=$((FAILS+1)); }
else
    note "== BUILD SKIPPED (torch not found; set TORCH_PREFIX) =="
fi

# ------------------------------------------------------- GPU test rounds ----
# 整个 GPU 段持有一把 flock（共享机排队纪律）；构建在锁外完成。
exec 9>"$GPU_LOCK"
flock -w 7200 9 || { note "GPU lock busy (>7200s); aborting"; exit 1; }
note "== GPU lock acquired ($GPU_LOCK) =="

if [ -x "$BUILD/test_backend" ]; then
    run_case "test_backend" "$OUT/test_backend.log" \
        bash -c "cd '$REPO' && timeout 300 '$BUILD/test_backend'"
fi

# 共享磁盘缓存目录（冷/热两遍对比 + API 面测试共用）
CACHE_DIR="$OUT/djcache"; rm -rf "$CACHE_DIR"

if [ -x "$BUILD/test_jit_contract" ]; then
    # 两遍：第一遍冷编译（或已有磁盘缓存），第二遍必中磁盘缓存——比较 compile_ms
    run_case "test_jit_contract(run1:cold)" "$OUT/test_jit_contract_run1.log" \
        bash -c "cd '$REPO' && DJ_JIT_CACHE_DIR='$CACHE_DIR' timeout 600 '$BUILD/test_jit_contract'"
    run_case "test_jit_contract(run2:disk-cache)" "$OUT/test_jit_contract_run2.log" \
        bash -c "cd '$REPO' && DJ_JIT_CACHE_DIR='$CACHE_DIR' timeout 600 '$BUILD/test_jit_contract'"
    c1=$(grep -o 'compile_ms=[0-9.]*' "$OUT/test_jit_contract_run1.log" | head -1 | cut -d= -f2)
    c2=$(grep -o 'compile_ms=[0-9.]*' "$OUT/test_jit_contract_run2.log" | head -1 | cut -d= -f2)
    if [ -n "$c1" ] && [ -n "$c2" ]; then
        note "== disk-cache check: cold=${c1}ms warm=${c2}ms =="
        awk -v a="$c1" -v b="$c2" 'BEGIN { exit (b < a / 3) ? 0 : 1 }' \
            && note "   disk cache reuse OK" \
            || { note "   disk cache reuse FAIL (warm not faster)"; FAILS=$((FAILS+1)); }
    fi
    for f in "$OUT"/test_jit_contract_run*.log; do
        n=$(count_fails_in_log "$f"); [ "${n:-0}" -gt 0 ] && { note "   $f has $n FAIL"; FAILS=$((FAILS+n)); }
    done
fi

if [ -x "$BUILD/test_api_surface" ]; then
    run_case "test_api_surface" "$OUT/test_api_surface.log" \
        bash -c "cd '$REPO' && DJ_JIT_CACHE_DIR='$CACHE_DIR' timeout 600 '$BUILD/test_api_surface'"
    n=$(count_fails_in_log "$OUT/test_api_surface.log"); [ "${n:-0}" -gt 0 ] && { note "   test_api_surface.log has $n FAIL"; FAILS=$((FAILS+n)); }
fi

if [ -x "$BUILD/run_final_bench" ]; then
    run_case "run_final_bench" "$OUT/run_final_bench.log" \
        bash -c "cd '$REPO' && timeout 900 '$BUILD/run_final_bench'"
fi

if [ -x "$BUILD/bench_deepgemm_cpp" ]; then
    run_case "bench_deepgemm_cpp" "$OUT/bench_deepgemm_cpp.log" \
        bash -c "cd '$REPO/examples/deepgemm-cpp' && timeout 900 '$BUILD/bench_deepgemm_cpp'"
fi

if [ -x "$BUILD/test_attention_jit" ]; then
    run_case "test_attention_jit" "$OUT/test_attention_jit.log" \
        bash -c "cd '$REPO' && timeout 900 '$BUILD/test_attention_jit'"
    n=$(count_fails_in_log "$OUT/test_attention_jit.log"); [ "${n:-0}" -gt 0 ] && { FAILS=$((FAILS+n)); }
fi

# ------------------------------------------------- python integration -------
if [ -n "${VENV_PY:-}" ] && [ -x "${VENV_PY:-}" ]; then
    run_case "test_python_integration" "$OUT/test_python_integration.log" \
        env timeout 900 "$VENV_PY" "$HERE/test_python_integration.py"
    n=$(count_fails_in_log "$OUT/test_python_integration.log"); [ "${n:-0}" -gt 0 ] && { FAILS=$((FAILS+n)); }
else
    note "== test_python_integration SKIPPED (no python interpreter) =="
fi

# ---------------------------------------------------------------- summary ---
note ""
note "==== SUMMARY: $([ "$FAILS" -eq 0 ] && echo ALL_PASS || echo "FAILURES=$FAILS") ===="
note "==== logs: $OUT ===="
exit $([ "$FAILS" -eq 0 ] && echo 0 || echo 1)