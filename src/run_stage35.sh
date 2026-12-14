#!/usr/bin/env bash
set -euo pipefail

# Stage 35（审核修订版）分段启动脚本：先跑 smoke_35a -> phase_35a，不默认直接跑 all。
# 用法:
#   bash run_stage35.sh smoke_35a   # Phase 35A 最小冒烟（2 选择 + 1 确认 + 3 随机种子）
#   bash run_stage35.sh phase_35a   # Phase 35A 16 选择 + 8 独立确认 + 3 种子匹配随机对照
#   bash run_stage35.sh phase_35b   # Phase 35B 按原图名分组 4 折 CV + 内部留出图真实 2B RD 锁步数（~2 分钟）
#   bash run_stage35.sh phase_35c   # Phase 35C M0/M1/M2/M3 × 3 种子 20 图开发集真实 0B/2B 全量评估（~5 分钟）

MODE="${1:-smoke_35a}"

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
  --teacher-bank-dir "$EXP/stage34-teacher-scaling-1.8/teachers_train"
  --dev-diag-bank-dir "$EXP/stage34-teacher-scaling-1.8/dev_diag_teachers_eval_only"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --checkpoint-lambda 1.8
  --fd-eps 0.03
)

OUT="$EXP/stage35-action-value-1.8"

case "$MODE" in
  smoke_35a)
    SMOKE_OUT="$(mktemp -d "$EXP/stage35-smoke-XXXXXX")/result"
    "$PY" -u "$EXP/35_onedc_action_value.py" "${COMMON_ARGS[@]}" \
      --phase 35a \
      --smoke --oracle-train-n 2 \
      --oracle-confirm-n 1 \
      --oracle-random-seeds 3 \
      --output "$SMOKE_OUT" 2>&1 | tee "$SMOKE_OUT.log"
    ;;
  phase_35a)
    "$PY" -u "$EXP/35_onedc_action_value.py" "${COMMON_ARGS[@]}" \
      --phase 35a \
      --resume \
      --oracle-train-n 16 \
      --oracle-confirm-n 8 \
      --oracle-random-seeds 3 \
      --output "$OUT" 2>&1 | tee -a "$OUT.35a.log"
    ;;
  phase_35b)
    "$PY" -u "$EXP/35_onedc_action_value.py" "${COMMON_ARGS[@]}" \
      --phase 35b \
      --resume \
      --schedule-steps 200 \
      --cv-top-candidates 3 \
      --cv-rd-holdout-n 8 \
      --output "$OUT" 2>&1 | tee -a "$OUT.35b.log"
    ;;
  phase_35c)
    "$PY" -u "$EXP/35_onedc_action_value.py" "${COMMON_ARGS[@]}" \
      --phase 35c \
      --resume \
      --output "$OUT" 2>&1 | tee -a "$OUT.35c.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke_35a | phase_35a | phase_35b | phase_35c)" >&2
    exit 1
    ;;
esac
