#!/usr/bin/env bash
set -euo pipefail

# 分段验收启动脚本：默认只跑最小冒烟测试，避免盲烧 GPU 算力。
# 用法:
#   bash run_stage33.sh smoke_a        # Part A 单图冒烟（~15 秒）
#   bash run_stage33.sh part_a         # Part A 全量 20 张开发图（upd0 / upd32 / upd64）
#   bash run_stage33.sh smoke_b_warm1  # Part B 单图 warm-start 教师 + 因果先验 + 动作缓存验收
#   bash run_stage33.sh part_b_warm    # Part B 16 图 warm-start 完整过拟合与容量/优化器诊断（支持断点续跑）
#   bash run_stage33.sh part_b_zero    # Part B 16 图 zero-start 对照（支持断点续跑）

MODE="${1:-smoke_a}"

export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python

COMMON_ARGS=(
  --repo "$EXP/onedc-source-12O0mh/extracted/onedc-df37891d3ec7d3a2698bc126ea1f6b588ed3369d"
  --unet-config "$EXP/model-configs-ER5lo7/unet.json"
  --scheduler-config "$EXP/model-configs-ER5lo7/scheduler.json"
  --vae "$EXP/vae-download-QIlGAB"
  --checkpoint-dir "$EXP/lambda18-verified-kv01Lm"
  --manifest "$EXP/div2k_kodak_split.json"
  --iqa-packages /root/autodl-tmp/diffeic-smoke/runtime/lib/python3.12/site-packages
  --checkpoint-lambda 1.8
)

CKPT_UPD0="$EXP/stage31-realrate-antithetic/hz.safetensors"
CKPT_UPD32="$EXP/stage32b-subcoord16-1.8/hz_upd032.safetensors"
CKPT_UPD64="$EXP/stage32b-subcoord16-1.8/hz_upd064.safetensors"

case "$MODE" in
  smoke_a)
    OUT="$EXP/stage33-smoke-a"
    rm -rf "$OUT"
    "$PY" -u "$EXP/33_onedc_overfit_and_shuffle.py" "${COMMON_ARGS[@]}" \
      --part a \
      --ckpt-antithetic "$CKPT_UPD0" \
      --ckpt-subcoord32 "$CKPT_UPD32" \
      --ckpt-subcoord "$CKPT_UPD64" \
      --dev-limit 1 \
      --shuffle-seeds 1 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  part_a)
    OUT="$EXP/stage33-part-a-shuffle-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/33_onedc_overfit_and_shuffle.py" "${COMMON_ARGS[@]}" \
      --part a \
      --ckpt-antithetic "$CKPT_UPD0" \
      --ckpt-subcoord32 "$CKPT_UPD32" \
      --ckpt-subcoord "$CKPT_UPD64" \
      --shuffle-seeds 5 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  smoke_b_warm1)
    OUT="$EXP/stage33-smoke-b-warm1"
    rm -rf "$OUT"
    "$PY" -u "$EXP/33_onedc_overfit_and_shuffle.py" "${COMMON_ARGS[@]}" \
      --part b \
      --n-train-max 1 \
      --teacher-start warm \
      --ckpt-antithetic "$CKPT_UPD0" \
      --capture-actions \
      --teacher-only \
      --free-grid-steps 0 \
      --fd-eps 0.03 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  part_b_warm)
    OUT="$EXP/stage33-part-b-warm-1.8"
    "$PY" -u "$EXP/33_onedc_overfit_and_shuffle.py" "${COMMON_ARGS[@]}" \
      --part b \
      --resume \
      --n-train-max 16 \
      --teacher-start warm \
      --ckpt-antithetic "$CKPT_UPD0" \
      --capture-actions \
      --fd-eps 0.03 \
      --free-grid-steps 4 \
      --widths 32,64,128 \
      --sup-steps 400 \
      --online-start warm \
      --online-updates 32 \
      --output "$OUT" 2>&1 | tee -a "$OUT.log"
    ;;
  part_b_zero)
    OUT="$EXP/stage33-part-b-zero-1.8"
    "$PY" -u "$EXP/33_onedc_overfit_and_shuffle.py" "${COMMON_ARGS[@]}" \
      --part b \
      --resume \
      --n-train-max 16 \
      --teacher-start zero \
      --capture-actions \
      --fd-eps 0.03 \
      --free-grid-steps 4 \
      --widths 32,64,128 \
      --sup-steps 400 \
      --online-start cold \
      --online-updates 32 \
      --output "$OUT" 2>&1 | tee -a "$OUT.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke_a | part_a | smoke_b_warm1 | part_b_warm | part_b_zero)" >&2
    exit 1
    ;;
esac
