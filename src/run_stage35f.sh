#!/usr/bin/env bash
set -euo pipefail

# Stage 35F：跨尺度稳健动作价值诊断（7 尺度扫描 + 符号翻转机制检验 + 留一尺度验证 + Top-8/eta=0.5 真实 0B/2B Oracle 对照）。
# 零新网络、零重训、零扩大教师库、绝不触碰 20 张开发验证图与 Kodak/CLIC。
# 用法:
#   bash run_stage35f.sh smoke        # 1 图 × 2 坐标冒烟（~35 秒）
#   bash run_stage35f.sh full         # 8 图 × 16 坐标 × 7 尺度全量诊断（~5-6 分钟）
#   bash run_stage35f.sh full-resume  # 从逐图 record.json 断点续跑 full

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
  --stage35e-raw "$EXP/stage35e-rate-constrained-1.8/actions_raw.json"
  --stage35c-ckpt-dir "$EXP/stage35-action-value-1.8/phase35c_eval/checkpoints"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --checkpoint-lambda 1.8
  --fd-eps 0.03
)

case "$MODE" in
  smoke)
    OUT="$EXP/stage35f-smoke"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35f_onedc_cross_scale_action_value.py" "${COMMON_ARGS[@]}" \
      --n-images 1 \
      --n-coords 2 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  full)
    OUT="$EXP/stage35f-cross-scale-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/35f_onedc_cross_scale_action_value.py" "${COMMON_ARGS[@]}" \
      --n-images 8 \
      --n-coords 16 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  full-resume)
    OUT="$EXP/stage35f-cross-scale-1.8"
    "$PY" -u "$EXP/35f_onedc_cross_scale_action_value.py" "${COMMON_ARGS[@]}" \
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
