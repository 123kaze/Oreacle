#!/usr/bin/env bash
set -euo pipefail

export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python
OUT="$EXP/stage32b-fd-pilot-1.8"

rm -rf "$OUT"
"$PY" -u "$EXP/32b_onedc_fd_pilot.py" \
  --repo "$EXP/onedc-source-12O0mh/extracted/onedc-df37891d3ec7d3a2698bc126ea1f6b588ed3369d" \
  --unet-config "$EXP/model-configs-ER5lo7/unet.json" \
  --scheduler-config "$EXP/model-configs-ER5lo7/scheduler.json" \
  --vae "$EXP/vae-download-QIlGAB" \
  --checkpoint-dir "$EXP/lambda18-verified-kv01Lm" \
  --manifest "$EXP/div2k_kodak_split.json" \
  --iqa-packages /root/autodl-tmp/diffeic-smoke/runtime/lib/python3.12/site-packages \
  --stage32a-dir "$EXP/stage32a-grad-diagnosis-1.8" \
  --init-weights "$EXP/stage31-realrate-antithetic/hz.safetensors" \
  --checkpoint-lambda 1.8 \
  --updates 64 \
  --accumulation 4 \
  --eval-updates "32,64" \
  --lr 2e-4 \
  --min-lr-ratio 0.2 \
  --output "$OUT" 2>&1 | tee "$OUT.log"
