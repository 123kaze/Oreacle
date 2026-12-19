#!/usr/bin/env bash
# Stage 42 must run from a new isolated directory containing inputs/ and src/.
set -euo pipefail
SRC=$(cd -- "$(dirname -- "$0")" && pwd)
RUN=$(dirname -- "$SRC")
ROOT=${ONEDC_ROOT:-$(dirname -- "$RUN")}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
export HF_HUB_OFFLINE=1
exec 9>"$RUN/queue.lock"
flock -n 9
trap 'printf "[42] queue exit=%d\n" "$?"' EXIT
for rate in 1.8 2.9 4.6; do
    "$ROOT/runtime/bin/python" -I -u "$SRC/42_onedc_budget_matched.py" \
        run --root "$ROOT" --run-dir "$RUN" --rate "$rate"
done
"$ROOT/runtime/bin/python" -I -u "$SRC/42_onedc_budget_matched.py" \
    report --root "$ROOT" --run-dir "$RUN"
