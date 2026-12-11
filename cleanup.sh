#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_usage() {
    echo "Disk usage in ${PROJECT_ROOT}:"
    du -sh "${PROJECT_ROOT}"/.tools "${PROJECT_ROOT}"/.local_env "${PROJECT_ROOT}"/.venv "${PROJECT_ROOT}"/data "${PROJECT_ROOT}"/outputs 2>/dev/null || true
    du -sh "${PROJECT_ROOT}"
}

case "${1:-status}" in
    status)
        show_usage
        echo ""
        echo "Usage:"
        echo "  ./cleanup.sh status   # Show disk usage"
        echo "  ./cleanup.sh cache    # Clear pip/uv/tmp caches (keeps venv, models, outputs)"
        echo "  ./cleanup.sh env      # Remove .tools, .local_env, .venv, data (keeps src & outputs)"
        echo "  ./cleanup.sh all      # Remove all generated files (env, caches, data, outputs; keeps src)"
        ;;
    cache)
        rm -rf "${PROJECT_ROOT}/.local_env/uv_cache" \
               "${PROJECT_ROOT}/.local_env/pip_cache" \
               "${PROJECT_ROOT}/.local_env/tmp" \
               "${PROJECT_ROOT}/.local_env/xdg_cache"
        echo "Caches cleared."
        show_usage
        ;;
    env)
        rm -rf "${PROJECT_ROOT}/.tools" \
               "${PROJECT_ROOT}/.local_env" \
               "${PROJECT_ROOT}/.venv" \
               "${PROJECT_ROOT}/data"
        echo "Environment and datasets removed. Source code and outputs preserved."
        show_usage
        ;;
    all)
        rm -rf "${PROJECT_ROOT}/.tools" \
               "${PROJECT_ROOT}/.local_env" \
               "${PROJECT_ROOT}/.venv" \
               "${PROJECT_ROOT}/data" \
               "${PROJECT_ROOT}/outputs"
        echo "All generated files removed. Source code preserved."
        show_usage
        ;;
    *)
        echo "Unknown option: $1"
        exit 1
        ;;
esac
