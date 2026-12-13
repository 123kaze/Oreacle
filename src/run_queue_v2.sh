#!/usr/bin/env bash
set -u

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
  --oracle-dir "$EXP/oracle-trajectory-glp6Ii/oracle-1.8"
  --checkpoint-lambda 1.8
  --seed 231
  --pix-weight 0.0
  --lpips-weight 1.0
  --dists-weight 0.5
  --rate-weight 1.8
  --crop-size 512
  --lr 2e-3
  --min-lr-ratio 0.1
  --updates 200
  --accumulation 4
  --byte-tolerance 8
  --log-every 100
)

echo "[$(date '+%F %T')] Starting Job 1: v2 smooth8 (grid=8, lr=2e-3->2e-4)"
"$PY" -u "$EXP/27_onedc_free_heads_v2.py" "${COMMON_ARGS[@]}" --head-grid 8 --output "$EXP/heads-lambda18-v2-smooth8" > "$EXP/heads-lambda18-v2-smooth8.log" 2>&1
RC1=$?
echo "[$(date '+%F %T')] Job 1 (smooth8) exited with code $RC1"

sleep 5
echo "[$(date '+%F %T')] Starting Job 2: v2 full32 (grid=32, lr=2e-3->2e-4)"
"$PY" -u "$EXP/27_onedc_free_heads_v2.py" "${COMMON_ARGS[@]}" --head-grid 32 --output "$EXP/heads-lambda18-v2-full32" > "$EXP/heads-lambda18-v2-full32.log" 2>&1
RC2=$?
echo "[$(date '+%F %T')] Job 2 (full32) exited with code $RC2"

cat <<DONE > "$EXP/queue_v2_done.txt"
finished_at=$(date '+%F %T')
smooth8_rc=$RC1
full32_rc=$RC2
DONE
echo "[$(date '+%F %T')] ALL QUEUE JOBS FINISHED (RC1=$RC1, RC2=$RC2)"
