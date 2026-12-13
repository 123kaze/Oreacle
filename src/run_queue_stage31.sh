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
  --head-grid 8
  --alpha 8.0
  --rate-mode ste_real
  --arms hz,h_shuffled_z,h,z
  --seed 231
  --pix-weight 0.0
  --lpips-weight 1.0
  --dists-weight 1.0
  --rate-weight 1.8
  --crop-size 512
  --lr 5e-4
  --min-lr-ratio 0.1
  --updates 400
  --accumulation 4
  --byte-tolerance 8
  --log-every 100
)

echo "[$(date '+%F %T')] Stage 31 queue waiting for PID 24567 (stage30-hz-InjqHM)..."
while kill -0 24567 2>/dev/null; do
  sleep 10
done
sleep 5

echo "[$(date '+%F %T')] Starting Job 1: stage31-realrate-ste (4 arms x 400 updates, real STE rate + 1:1 LPIPS/DISTS)"
"$PY" -u "$EXP/31_onedc_objective_aligned.py" "${COMMON_ARGS[@]}" \
  --distortion-mode ste \
  --output "$EXP/stage31-realrate-ste" > "$EXP/stage31-realrate-ste.log" 2>&1
RC1=$?
echo "[$(date '+%F %T')] Job 1 (realrate-ste) exited with code $RC1"

sleep 5
echo "[$(date '+%F %T')] Starting Job 2: stage31-realrate-antithetic (4 arms x 400 updates, real STE rate + antithetic real-error STE + 1:1 LPIPS/DISTS)"
"$PY" -u "$EXP/31_onedc_objective_aligned.py" "${COMMON_ARGS[@]}" \
  --distortion-mode antithetic \
  --output "$EXP/stage31-realrate-antithetic" > "$EXP/stage31-realrate-antithetic.log" 2>&1
RC2=$?
echo "[$(date '+%F %T')] Job 2 (realrate-antithetic) exited with code $RC2"

cat <<DONE > "$EXP/queue_stage31_done.txt"
finished_at=$(date '+%F %T')
realrate_ste_rc=$RC1
realrate_antithetic_rc=$RC2
DONE
echo "[$(date '+%F %T')] ALL STAGE 31 JOBS FINISHED (RC1=$RC1, RC2=$RC2)"
