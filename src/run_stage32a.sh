#!/usr/bin/env bash
set -euo pipefail

export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python

# 默认先跑 1 张图做端到端冒烟，传入 full 则跑完 8 张图 + Part B 补评
MODE="${1:-full}"
if [ "$MODE" = "smoke1" ]; then
  OUT="$EXP/stage32a-smoke1-1.8"
  EXTRA=(--max-images 1)
else
  OUT="$EXP/stage32a-grad-diagnosis-1.8"
  EXTRA=(--max-images 8 --eval-antithetic-dir "$EXP/stage31-realrate-antithetic")
fi

rm -rf "$OUT"
"$PY" -u "$EXP/32_onedc_grad_diagnosis.py" \
  --repo "$EXP/onedc-source-12O0mh/extracted/onedc-df37891d3ec7d3a2698bc126ea1f6b588ed3369d" \
  --unet-config "$EXP/model-configs-ER5lo7/unet.json" \
  --scheduler-config "$EXP/model-configs-ER5lo7/scheduler.json" \
  --vae "$EXP/vae-download-QIlGAB" \
  --checkpoint-dir "$EXP/lambda18-verified-kv01Lm" \
  --manifest "$EXP/div2k_kodak_split.json" \
  --iqa-packages /root/autodl-tmp/diffeic-smoke/runtime/lib/python3.12/site-packages \
  --oracle-dir "$EXP/smooth-oracle-6BQXoW/oracle-1.8" \
  --checkpoint-lambda 1.8 \
  --fd-eps "0.015,0.03" \
  --step-stds "0.005,0.015,0.025" \
  "${EXTRA[@]}" \
  --output "$OUT" 2>&1 | tee "$OUT.log"
