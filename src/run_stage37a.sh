#!/usr/bin/env bash
set -euo pipefail

# Stage 37A：结构化联合量化操作 RD 价值学习（复用 Stage 36B 24 图 Bank S 自包含资产，零新增码流编码）。
# 不修改冻结 OneDC、不修改 16 槽位 Bank S、不触碰最终测试集。
# 用法:
#   bash run_stage37a.sh

EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python
OUT="$EXP/stage37a-joint-action-value-1.8"

rm -rf "$OUT"
"$PY" -u "$EXP/37a_onedc_joint_action_value.py" \
  --stage36b-dir "$EXP/stage36b-action-bank-1.8" \
  --output "$OUT" \
  --seeds 231,1231,2231 \
  --ridge-lambda 50.0 \
  --lr 1e-3 \
  --weight-decay 1e-2 \
  --rank-beta 0.5 \
  --rank-tau 0.5 \
  --device auto 2>&1 | tee "$OUT.log"
