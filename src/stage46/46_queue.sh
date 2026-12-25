#!/usr/bin/env bash
set -euo pipefail
umask 077
SRC=$(cd -- "$(dirname -- "$0")" && pwd)
RUN=$(dirname -- "$SRC")
ROOT=$(dirname -- "$RUN")
PY="$ROOT/runtime/bin/python"
cd "$RUN"
exec 9>"$RUN/queue.lock"
flock -n 9
[[ ! -e results/locked.json && ! -e queue.exit && ! -e queue.pid ]]
trap 'rc=$?; printf "%d\n" "$rc" > "$RUN/queue.exit"; printf "QUEUE EXIT %s at %s\n" "$rc" "$(date -Is)"' EXIT
printf '%s\n' "$$" > "$RUN/queue.pid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
printf 'QUEUE START %s pid=%s\n' "$(date -Is)" "$$"
"$PY" -I -u -B "$SRC/46_tests.py"
"$PY" -I -u -B "$SRC/46_run.py" freeze
"$PY" -I -u -B "$SRC/46_run.py" gate
"$PY" -I -u -B "$SRC/46_audit.py" gate
for rate in 1.8 2.9 4.6; do
  "$PY" -I -u -B "$SRC/46_run.py" "$rate"
  "$PY" -I -u -B "$SRC/46_audit.py" "$rate"
done
"$PY" -I -u -B "$SRC/46_audit.py"
