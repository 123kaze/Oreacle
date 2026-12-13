#!/usr/bin/env bash
# Strict local isolation: ALL Python binaries, venvs, pip/uv/torch/HF/matplotlib caches
# stay strictly inside this project folder. Deleting this folder removes 100% of files.

# source 时由当前 shell 解析脚本，使用各自的脚本路径定位项目根目录。
if [ -n "${ZSH_VERSION:-}" ]; then
    PROJECT_ROOT="${${(%):-%x}:a:h}"
else
    PROJECT_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 1
fi
export PROJECT_ROOT
export LOCAL_ENV="${PROJECT_ROOT}/.local_env"

mkdir -p "${LOCAL_ENV}/python" \
         "${LOCAL_ENV}/uv_cache" \
         "${LOCAL_ENV}/pip_cache" \
         "${LOCAL_ENV}/torch_cache" \
         "${LOCAL_ENV}/hf_cache" \
         "${LOCAL_ENV}/xdg_cache" \
         "${LOCAL_ENV}/mpl_cache" \
         "${LOCAL_ENV}/tmp"

export PATH="${PROJECT_ROOT}/.venv/bin:${PROJECT_ROOT}/.tools:${PATH}"
export UV_PYTHON_INSTALL_DIR="${LOCAL_ENV}/python"
export UV_CACHE_DIR="${LOCAL_ENV}/uv_cache"
export UV_LINK_MODE="copy"
export PIP_CACHE_DIR="${LOCAL_ENV}/pip_cache"
export TORCH_HOME="${LOCAL_ENV}/torch_cache"
export HF_HOME="${LOCAL_ENV}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${LOCAL_ENV}/hf_cache/hub"
export XDG_CACHE_HOME="${LOCAL_ENV}/xdg_cache"
export MPLCONFIGDIR="${LOCAL_ENV}/mpl_cache"
export TMPDIR="${LOCAL_ENV}/tmp"
export PYTORCH_ENABLE_MPS_FALLBACK=1
