#!/usr/bin/env bash
set -euo pipefail

# Stage 35D：冻结 M1/M3 权重，仅替换连续正收益门控决策策略（D0 硬 Top-16 vs D1 连续 Top-16 vs D2 连续全格）。
# 零重训、零新教师、零新特征。
# 用法:
#   bash run_stage35d.sh smoke    # 2 训练标定图 + 1 开发图冒烟（~2 分钟）
#   bash run_stage35d.sh full     # 8 训练标定图 + 20 开发验证图全量 3 种子评估（~20 分钟）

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
  --teacher-bank-dir "$EXP/stage34-teacher-scaling-1.8/teachers_train"
  --dev-diag-bank-dir "$EXP/stage34-teacher-scaling-1.8/dev_diag_teachers_eval_only"
  --stage35c-ckpt-dir "$EXP/stage35-action-value-1.8/phase35c_eval/checkpoints"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --checkpoint-lambda 1.8
  --fd-eps 0.03
  --eta-cap 1.0
  --tau-mults 0.5,1.0,2.0
)

case "$MODE" in
  smoke)
    OUT="$EXP/stage35d-smoke"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35d_onedc_action_policy.py" "${COMMON_ARGS[@]}" \
      --calib-train-n 2 \
      --dev-limit 1 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  full)
    OUT="$EXP/stage35d-action-policy-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35d_onedc_action_policy.py" "${COMMON_ARGS[@]}" \
      --calib-train-n 8 \
      --dev-limit 0 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke | full)" >&2
    exit 1
    ;;
esac
