#!/usr/bin/env bash
set -u

export TORCH_HOME=/root/autodl-tmp/diffeic-smoke/torch-cache
export HF_HOME=/root/autodl-tmp/diffeic-smoke/hf-cache
EXP=/root/autodl-tmp/onedc-exp
PY=/root/autodl-tmp/onedc-exp/runtime/bin/python

BASE_ARGS=(
  --repo "$EXP/onedc-source-12O0mh/extracted/onedc-df37891d3ec7d3a2698bc126ea1f6b588ed3369d"
  --unet-config "$EXP/model-configs-ER5lo7/unet.json"
  --scheduler-config "$EXP/model-configs-ER5lo7/scheduler.json"
  --vae "$EXP/vae-download-QIlGAB"
  --manifest "$EXP/div2k_kodak_split.json"
  --iqa-packages /root/autodl-tmp/diffeic-smoke/runtime/lib/python3.12/site-packages
  --seed 231
  --byte-tolerance 8
  --lpips-weight 1.0
  --dists-weight 0.5
  --num-draws 3
  --max-global-scale 24
)

echo "[$(date '+%F %T')] Stage 28 queue waiting for PID 14646 (run_queue_v2.sh)..."
while kill -0 14646 2>/dev/null; do
  sleep 10
done
sleep 5

echo "[$(date '+%F %T')] Starting Mech A: Stage 26 lambda=1.8"
"$PY" -u "$EXP/28_onedc_allocation_mechanism.py" "${BASE_ARGS[@]}" \
  --checkpoint-dir "$EXP/lambda18-verified-kv01Lm" \
  --checkpoint-lambda 1.8 \
  --oracle-dir "$EXP/smooth-oracle-6BQXoW/oracle-1.8" \
  --output "$EXP/mechanism-s26-1.8" > "$EXP/mechanism-s26-1.8.log" 2>&1
RCA=$?
echo "[$(date '+%F %T')] Mech A exited with code $RCA"

sleep 3
echo "[$(date '+%F %T')] Starting Mech B: Stage 24 lambda=1.8"
"$PY" -u "$EXP/28_onedc_allocation_mechanism.py" "${BASE_ARGS[@]}" \
  --checkpoint-dir "$EXP/lambda18-verified-kv01Lm" \
  --checkpoint-lambda 1.8 \
  --oracle-dir "$EXP/oracle-trajectory-glp6Ii/oracle-1.8" \
  --output "$EXP/mechanism-s24-1.8" > "$EXP/mechanism-s24-1.8.log" 2>&1
RCB=$?
echo "[$(date '+%F %T')] Mech B exited with code $RCB"

sleep 3
echo "[$(date '+%F %T')] Starting Mech C: Stage 26 lambda=4.6"
"$PY" -u "$EXP/28_onedc_allocation_mechanism.py" "${BASE_ARGS[@]}" \
  --checkpoint-dir "$EXP/lambda46-verified-gyE0Sy" \
  --checkpoint-lambda 4.6 \
  --oracle-dir "$EXP/smooth-oracle-6BQXoW/oracle-4.6" \
  --output "$EXP/mechanism-s26-4.6" > "$EXP/mechanism-s26-4.6.log" 2>&1
RCC=$?
echo "[$(date '+%F %T')] Mech C exited with code $RCC"

cat <<DONE > "$EXP/queue_stage28_done.txt"
finished_at=$(date '+%F %T')
s26_18_rc=$RCA
s24_18_rc=$RCB
s26_46_rc=$RCC
DONE
echo "[$(date '+%F %T')] ALL STAGE 28 JOBS FINISHED (RCA=$RCA, RCB=$RCB, RCC=$RCC)"
