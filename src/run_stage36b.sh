#!/usr/bin/env bash
set -euo pipefail

# Stage 36B：共享结构化联合量化动作库（K=16，R/P/S + Base3）与 3B（2B尺度+1B索引）真实码流可部署验证。
# 严格仅使用 Phase 1（8 图）提炼/拟合候选，Phase 2（16 图）作开发验证，绝不触碰 20 图 DEV-VAL 与 Kodak/CLIC。
# 用法:
#   bash run_stage36b.sh smoke         # 1 Phase1 + 1 Phase2 × R,P,S 全 48 候选独立回环冒烟（~2.5 分钟）
#   bash run_stage36b.sh step1         # 36B-1：R,P + Base3（Phase1 8图 + Phase2 16图，~12 分钟）
#   bash run_stage36b.sh step1-resume  # 断点续跑 36B-1
#   bash run_stage36b.sh step2         # 36B-2：在同一目录复用缓存并追加运行主方案 S（~6.5 分钟）
#   bash run_stage36b.sh all-resume    # 断点续跑全部 R,P,S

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
  --phase1-dir "$EXP/stage36a-phase1-8img-1.8"
  --phase2-36a-dir "$EXP/stage36a-phase2-16img-1.8"
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --ckpt-m2 "$EXP/stage35-action-value-1.8/phase35c_eval/checkpoints/M2_s2.safetensors"
  --stage31-plan "$EXP/stage31-realrate-antithetic/plan.json"
  --checkpoint-lambda 1.8
  --ridge-lambda 100.0
)

OUT_FULL="$EXP/stage36b-action-bank-1.8"

case "$MODE" in
  smoke)
    OUT="$EXP/stage36b-smoke"
    rm -rf "$OUT"
    "$PY" -u "$EXP/36b_onedc_structured_action_bank.py" "${COMMON_ARGS[@]}" \
      --banks R,P,S \
      --n-phase1-eval 1 \
      --n-phase2-eval 1 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  step1)
    rm -rf "$OUT_FULL"
    "$PY" -u "$EXP/36b_onedc_structured_action_bank.py" "${COMMON_ARGS[@]}" \
      --banks R,P \
      --n-phase1-eval 8 \
      --n-phase2-eval 16 \
      --output "$OUT_FULL" 2>&1 | tee "$OUT_FULL.step1.log"
    ;;
  step1-resume)
    "$PY" -u "$EXP/36b_onedc_structured_action_bank.py" "${COMMON_ARGS[@]}" \
      --banks R,P \
      --n-phase1-eval 8 \
      --n-phase2-eval 16 \
      --resume \
      --output "$OUT_FULL" 2>&1 | tee -a "$OUT_FULL.step1.log"
    ;;
  step2)
    "$PY" -u "$EXP/36b_onedc_structured_action_bank.py" "${COMMON_ARGS[@]}" \
      --banks R,P,S \
      --n-phase1-eval 8 \
      --n-phase2-eval 16 \
      --resume \
      --output "$OUT_FULL" 2>&1 | tee "$OUT_FULL.step2.log"
    ;;
  all-resume)
    "$PY" -u "$EXP/36b_onedc_structured_action_bank.py" "${COMMON_ARGS[@]}" \
      --banks R,P,S \
      --n-phase1-eval 8 \
      --n-phase2-eval 16 \
      --resume \
      --output "$OUT_FULL" 2>&1 | tee -a "$OUT_FULL.step2.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke | step1 | step1-resume | step2 | all-resume)" >&2
    exit 1
    ;;
esac
