#!/usr/bin/env bash
set -u

export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python
OUT="$EXP/stage32b-subcoord16-1.8"

echo "[$(date '+%F %T')] Waiting for PID 38734 (rademacher_K8 pilot)..."
while kill -0 38734 2>/dev/null; do
  sleep 5
done
sleep 5

rm -rf "$OUT"
echo "[$(date '+%F %T')] Starting audited Stage 32B v2 (min-cos=0.30 -> unbiased subcoord_K16_e030)..."
"$PY" -u "$EXP/32b_onedc_fd_pilot_v2.py" \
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
  --min-cos 0.30 \
  --updates 64 \
  --accumulation 4 \
  --eval-updates "32,64" \
  --lr 2e-4 \
  --min-lr-ratio 0.2 \
  --output "$OUT" > "$OUT.log" 2>&1
RC=$?

cat <<DONE > "$EXP/queue_32b_subcoord_done.txt"
finished_at=$(date '+%F %T')
rc=$RC
DONE
echo "[$(date '+%F %T')] Audited Stage 32B v2 exited with code $RC"
