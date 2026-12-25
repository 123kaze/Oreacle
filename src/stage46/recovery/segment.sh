#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
RUN=$PWD
PY="$RUN/../runtime/bin/python"
[[ "$RUN" == */stage46-tail9-v1-ILRainuS && $# -eq 1 ]]
exec 9>"$RUN/segment.mutex"
flock -n 9
[[ ! -e segment.pid && ! -e segment.exit && ! -e segment.started.json && ! -e segment.complete.json ]]
set -C
printf '%s\n' "$$" > segment.pid
trap 'rc=$?; printf "%d\n" "$rc" > segment.exit; printf "SEGMENT EXIT %s at %s\n" "$rc" "$(date -Is)"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
export TMPDIR="$RUN/tmp"
printf 'SEGMENT LAUNCH %s pid=%s\n' "$(date -Is)" "$$"
printf '%s  segment.lock.json\n' "$1" | sha256sum -c -
"$PY" -I -u -B segment.py execute "$1"
"$PY" -I -u -B src/46_audit.py 4.6
"$PY" -I -u -B src/46_audit.py
"$PY" -I -u -B segment.py finish "$1"
