#!/usr/bin/env bash
set -euo pipefail

# Stage 35E：码率约束下的真实量化动作价值诊断（E0 -> E1 -> E2 -> E3 + 同子集 Oracle 联合对照 + 冻结 M1/M3 训练域一致性）。
# 零新网络、零重训、零大批量新教师、绝不触碰开发集与 Kodak/CLIC。
# 用法:
#   bash run_stage35e.sh smoke        # 1 图 × 2 坐标 = 4 动作冒烟（~40 秒）
#   bash run_stage35e.sh full         # 8 图 × 16 坐标 = 256 动作全量诊断（~12-15 分钟）
#   bash run_stage35e.sh full-resume  # 从已保存的逐图 record.json 断点续跑 full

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
  --stage35c-ckpt-dir "$EXP/stage35-action-value-1.8/phase35c_eval/checkpoints"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --checkpoint-lambda 1.8
  --fd-eps 0.03
)

case "$MODE" in
  smoke)
    OUT="$EXP/stage35e-smoke"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35e_onedc_rate_constrained_action_value.py" "${COMMON_ARGS[@]}" \
      --n-images 1 \
      --n-coords 2 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  full)
    OUT="$EXP/stage35e-rate-constrained-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35e_onedc_rate_constrained_action_value.py" "${COMMON_ARGS[@]}" \
      --n-images 8 \
      --n-coords 16 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  full-resume)
    OUT="$EXP/stage35e-rate-constrained-1.8"
    "$PY" -u "$EXP/35e_onedc_rate_constrained_action_value.py" "${COMMON_ARGS[@]}" \
      --n-images 8 \
      --n-coords 16 \
      --resume \
      --output "$OUT" 2>&1 | tee -a "$OUT.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke | full | full-resume)" >&2
    exit 1
    ;;
esac
