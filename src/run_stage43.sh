#!/usr/bin/env bash
# Run from a separate Stage 43 directory. Reuse only Stage 42 saved winners.
set -euo pipefail
SRC=$(cd -- "$(dirname -- "$0")" && pwd)
RUN=$(dirname -- "$SRC")
ROOT=${ONEDC_ROOT:-$(dirname -- "$RUN")}
PARENT=${STAGE42_RUN:-$ROOT/stage42-budget-v1-20261219}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
export HF_HUB_OFFLINE=1
exec 9>"$RUN/queue.lock"
flock -n 9
trap 'printf "[43] queue exit=%d\n" "$?"' EXIT
for rate in 1.8 2.9 4.6; do
    "$ROOT/runtime/bin/python" -I -u "$SRC/43_onedc_independent_perceptual.py" \
        run --root "$ROOT" --parent "$PARENT" --run "$RUN" --rate "$rate"
done
"$ROOT/runtime/bin/python" -I -u "$SRC/43_onedc_independent_perceptual.py" \
    report --parent "$PARENT" --run "$RUN" > "$RUN/results/summary.json"
printf '[43] summary written\n'
