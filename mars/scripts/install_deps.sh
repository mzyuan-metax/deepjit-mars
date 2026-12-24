#!/usr/bin/env bash
# install_deps.sh — deepjit-mars 依赖安装（离线感知）
#
# 本项目为 header-only C++ 框架：构建依赖 = Mars HTHPCC SDK + g++(C++20)，
# 均在真机预置（/opt/hpcc + 系统 g++），无 pip 安装步骤。
# 可选 Python 面（deep_jit 扩展 + deep_gemm 集成）需要 torch 平台构建 + deep-gemm-mars wheel。
#
# 用法:
#   bash mars/scripts/install_deps.sh            # 自动检测离线环境
#   WHEELHOUSE=/path/to/whl bash mars/scripts/install_deps.sh
set -eu

HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
WHEELHOUSE="${WHEELHOUSE:-/home/test/wheelhouse}"
VENV_PY="${VENV_PY:-}"

echo "== deepjit-mars dependency check =="

# 1) SDK（必需）
if [ -x "$HPCC_PATH/htgpu_llvm/bin/htcc" ]; then
    echo "   [OK] HTHPCC SDK: $HPCC_PATH (htcc $($HPCC_PATH/htgpu_llvm/bin/htcc --version 2>/dev/null | head -1))"
else
    echo "   [FAIL] HTHPCC SDK not found at $HPCC_PATH — install SDK + driver first" >&2
    exit 1
fi

# 2) 主机编译器（必需）
if command -v g++ >/dev/null 2>&1; then
    echo "   [OK] g++: $(g++ --version | head -1)"
else
    echo "   [FAIL] g++ not found (C++20 required)" >&2
    exit 1
fi

# 3) Python 可选面：torch + deep_gemm（缺失只警告，不阻断 C++ 路径）
if [ -n "$VENV_PY" ] && [ -x "$VENV_PY" ]; then
    PY="$VENV_PY"
elif [ -x /home/test/venv-deepjit-func/bin/python ]; then
    PY=/home/test/venv-deepjit-func/bin/python
else
    PY="$(command -v python3 || true)"
fi

if [ -n "${PY:-}" ]; then
    if "$PY" -c "import torch" 2>/dev/null; then
        echo "   [OK] torch: $("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
    else
        echo "   [WARN] torch not importable — Python binding/integration tests will SKIP"
    fi
    if "$PY" -c "import deep_gemm" 2>/dev/null; then
        echo "   [OK] deep_gemm package present"
    else
        echo "   [WARN] deep_gemm not installed — backend routing tests (P3-P6) will SKIP"
        if [ -d "$WHEELHOUSE" ]; then
            echo "          offline install: $PY -m pip install --no-index --find-links $WHEELHOUSE deep-gemm"
        fi
    fi
    if "$PY" -c "import deep_jit" 2>/dev/null; then
        echo "   [OK] deep_jit extension importable"
    else
        echo "   [INFO] deep_jit extension not yet built — see QUICK_START §1.2 (g++ -shared)"
    fi
else
    echo "   [WARN] no python3 found — Python tests will SKIP"
fi

echo "== done (C++ path ready; Python面 optional) =="