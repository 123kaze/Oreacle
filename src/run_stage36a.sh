#!/usr/bin/env bash
set -euo pipefail

# Stage 36A：迭代联合率失真优化（A: Uniform 2B / B: Antithetic 2B + B_History / C: M2_s2 2B，T=0..4 轮）。
# 零新网络、零重训、不改码流协议、绝不触碰 20 张开发验证图与 Kodak/CLIC 最终测试集。
# 用法:
#   bash run_stage36a.sh smoke          # 1 图 × 3 起点 × 2 轮冒烟（~2 分钟）
#   bash run_stage36a.sh phase1         # 8 图 × 3 起点 × 4 轮 + B_History（~25 分钟）
#   bash run_stage36a.sh phase1-resume  # 断点续跑 phase1
#   bash run_stage36a.sh phase2         # 16 张教师库外确认图 × 3 起点 × 4 轮（仅在 phase1 达标后运行）
#   bash run_stage36a.sh phase2-resume  # 断点续跑 phase2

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
  --ckpt-antithetic "$EXP/stage31-realrate-antithetic/hz.safetensors"
  --ckpt-m2 "$EXP/stage35-action-value-1.8/phase35c_eval/checkpoints/M2_s2.safetensors"
  --stage31-plan "$EXP/stage31-realrate-antithetic/plan.json"
  --checkpoint-lambda 1.8
  --fd-eps 0.03
  --step-candidates 0.005,0.01,0.02,0.025,0.04,0.06
)

case "$MODE" in
  smoke)
    OUT="$EXP/stage36a-smoke"
    rm -rf "$OUT"
    "$PY" -u "$EXP/36a_onedc_iterative_joint_rdo.py" "${COMMON_ARGS[@]}" \
      --phase phase1 \
      --n-images 1 \
      --max-rounds 2 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  phase1)
    OUT="$EXP/stage36a-phase1-8img-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/36a_onedc_iterative_joint_rdo.py" "${COMMON_ARGS[@]}" \
      --phase phase1 \
      --n-images 8 \
      --max-rounds 4 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  phase1-resume)
    OUT="$EXP/stage36a-phase1-8img-1.8"
    "$PY" -u "$EXP/36a_onedc_iterative_joint_rdo.py" "${COMMON_ARGS[@]}" \
      --phase phase1 \
      --n-images 8 \
      --max-rounds 4 \
      --resume \
      --output "$OUT" 2>&1 | tee -a "$OUT.log"
    ;;
  phase2)
    OUT="$EXP/stage36a-phase2-16img-1.8"
    rm -rf "$OUT"
    "$PY" -u "$EXP/36a_onedc_iterative_joint_rdo.py" "${COMMON_ARGS[@]}" \
      --phase phase2 \
      --n-images 16 \
      --max-rounds 4 \
      --output "$OUT" 2>&1 | tee "$OUT.log"
    ;;
  phase2-resume)
    OUT="$EXP/stage36a-phase2-16img-1.8"
    "$PY" -u "$EXP/36a_onedc_iterative_joint_rdo.py" "${COMMON_ARGS[@]}" \
      --phase phase2 \
      --n-images 16 \
      --max-rounds 4 \
      --resume \
      --output "$OUT" 2>&1 | tee -a "$OUT.log"
    ;;
  *)
    echo "未知模式: $MODE (可选: smoke | phase1 | phase1-resume | phase2 | phase2-resume)" >&2
    exit 1
    ;;
esac
