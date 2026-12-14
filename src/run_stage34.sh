#!/usr/bin/env bash
set -euo pipefail

# Stage 34 教师规模与泛化消融启动脚本（默认单图冒烟，严格防盲烧 GPU）。
# 用法:
#   bash run_stage34.sh smoke          # 复用 Stage 33 首张教师 + 1 图开发集冒烟（~20 秒）
#   bash run_stage34.sh teachers_64    # 复用 16 张 + 补齐 48 张训练教师 + 4 张评估测距教师（支持断点续跑）
#   bash run_stage34.sh train_eval     # 仅读缓存跑 N16/N32/N64 × 3 种子训练 + 20 图开发集全量对比
#   bash run_stage34.sh full           # 一次性跑完 teachers_64 + train_eval（支持断点续跑）

MODE="${1:-smoke}"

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
  --seed-cache-dir "$EXP/stage33-part-b-warm-1.8/part_b_overfit/teachers"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --ckpt-subcoord32 "$EXP/stage32b-subcoord16-1.8/hz_upd032.safetensors"
  --ckpt-subcoord "$EXP/stage32b-subcoord16-1.8/hz_upd064.safetensors"
  --ckpt-stage33-w32 "$EXP/stage33-part-b-warm-1.8/part_b_overfit/student_sup_w32_n16.safetensors"
  --teacher-start warm
  --capture-actions
  --fd-eps 0.03
)

OUT="$EXP/stage34-teacher-scaling-1.8"

case "$MODE" in
  smoke)
    SMOKE_OUT="$EXP/stage34-smoke"
    rm -rf "$SMOKE_OUT"
    "$PY" -u "$EXP/34_onedc_teacher_scaling.py" "${COMMON_ARGS[@]}" \
      --phase all \
      --n-train-max 2 \
      --scales 2 \
      --seeds 33392 \
      --verify-seed-samples 1 \
      --dev-diag-count 1 \
      --dev-limit 1 \
      --sup-steps 50 \
      --output "$SMOKE_OUT" 2>&1 | tee "$SMOKE_OUT.log"
    ;;
  teachers_64)
    "$PY" -u "$EXP/34_onedc_teacher_scaling.py" "${COMMON_ARGS[@]}" \
      --phase teachers \
      --resume \
      --n-train-max 64 \
      --scales 16,32,64 \
      --dev-diag-count 4 \
      --output "$OUT" 2>&1 | tee -a "$OUT.teachers.log"
    ;;
  train_eval)
    "$PY" -u "$EXP/34_onedc_teacher_scaling.py" "${COMMON_ARGS[@]}" \
      --phase train_eval \
      --resume \
      --n-train-max 64 \
      --scales 16,32,64 \
      --seeds 33392,34392,35392 \
      --dev-diag-count 4 \
      --sup-steps 400 \
      --output "$OUT" 2>&1 | tee -a "$OUT.train_eval.log"
    ;;
  full)
    "$PY" -u "$EXP/34_onedc_teacher_scaling.py" "${COMMON_ARGS[@]}" \
      --phase all \
      --resume \
      --n-train-max 64 \
      --scales 16,32,64 \
      --seeds 33392,34392,35392 \
      --dev-diag-count 4 \
      --sup-steps 400 \
      --output "$OUT" 2>&1 | tee -a "$OUT.full.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke | teachers_64 | train_eval | full)" >&2
    exit 1
    ;;
esac
