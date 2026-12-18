#!/usr/bin/env bash
# Run on the experiment host with an isolated copy of src/. No downloads or cleanup.
set -euo pipefail
SRC=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=${ONEDC_ROOT:-/root/autodl-tmp/onedc-exp}
PY="$ROOT/runtime/bin/python"
TRAIN="$ROOT/stage37b-hard-v2"
GEOMETRY=${GEOMETRY:-native}
case "$GEOMETRY" in native|center512) ;; *) exit 2 ;; esac
OUT="$ROOT/stage38-v1-$GEOMETRY"
export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
export PYTHONUNBUFFERED=1
collect() {
    "$PY" -I -u "$SRC/37b_onedc_causal_action_value.py" "$1" --root "$ROOT" --output "$TRAIN"
}
policy() {
    "$PY" -I -u "$SRC/37b_onedc_policy.py" "$1" --root "$ROOT" --output "$TRAIN"
}
bench() {
    "$PY" -I -u "$SRC/38_onedc_benchmark.py" "$@" --root "$ROOT" --train "$TRAIN" --output "$OUT" --geometry "$GEOMETRY"
}
case "${1:-all}" in
    smoke) collect smoke ;;
    collect) collect collect ;;
    freeze|confirm) policy "$1" ;;
    gate|lock|report) bench "$1" ;;
    1.8|2.9|4.6) bench run --rate "$1"; bench report ;;
    all)
        if [[ ! -f "$TRAIN/frozen_policy.json" ]]; then
            if [[ ! -f "$TRAIN/train_complete.json" ]]; then
                collect smoke
                collect collect
            fi
            policy freeze
        fi
        if [[ ! -f "$TRAIN/decision.json" ]]; then policy confirm; fi
        # The decision can only remove Learned4. It never cancels Stage 38.
        if [[ ! -f "$OUT/locked.json" ]]; then
            bench gate
            bench lock
        fi
        for rate in 1.8 4.6 2.9; do
            if [[ "$rate" == 2.9 && ! -f "$ROOT/lambda29-verified/weights_manifest.json" ]]; then
                printf '%s\n' 'MISSING 2.9. Partial results only. No three-point BD-rate.' >&2
                bench report
                exit 3
            fi
            bench run --rate "$rate"
            bench report
        done ;;
    *) printf '%s\n' 'Expected smoke|collect|freeze|confirm|gate|lock|1.8|2.9|4.6|report|all' >&2; exit 2 ;;
esac
