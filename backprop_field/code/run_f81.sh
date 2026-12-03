#!/usr/bin/env bash
# [81st card] deep-zone hybrid delivery: arm A (narrow-band generalist,
# q in [36k, 54k]) + arm B (8 point specialists) + shared eval pipeline.
# Judged per docs/05 81st pre-registered criteria (deep live-line /
# coverage radius / Adam anchor).
set -u
ROOT=/mnt/sda/chengxirun/hologram_task/expanded_work/backprop_field_encoding
PY=/home/chengxirun/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=3
OUT_A=$ROOT/experiments/f81_deepband_s42

echo "[$(date)] F-81 arm A: narrow-band generalist training (q 36k-54k, 20k steps)" | tee -a "$ROOT/logs/f81.log"
$PY train_fa.py --arch cond \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 --grad-clip 1.0 \
  --q-min 36000 --q-max 54000 --p-band 0 \
  --seed 42 --device-id $GPU --output-dir "$OUT_A" \
  > "$ROOT/logs/train_f81_armA.log" 2>&1
echo "[$(date)] arm A train rc=$?" | tee -a "$ROOT/logs/f81.log"

echo "[$(date)] F-81 arm B: 8 point specialists (12 ep x 800 steps each)" | tee -a "$ROOT/logs/f81.log"
for Z in 78 82 86 90 95 100 105 110; do
  $PY f81_point_train.py --z $Z --wl 450 --device-id $GPU \
    --out "$ROOT/experiments/f81_pt${Z}" \
    > "$ROOT/logs/train_f81_pt${Z}.log" 2>&1
  echo "[$(date)] pt${Z} train rc=$?" | tee -a "$ROOT/logs/f81.log"
done

echo "[$(date)] F-81 regression gate r81 (frozen control re-measure)" | tee -a "$ROOT/logs/f81.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path /mnt/sda/chengxirun/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth \
  --tag regress_gate_r81 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r81_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r81.json" | tee -a "$ROOT/logs/f81.log"

echo "[$(date)] F-81 arm A eval: iso-q + fine z-scan 3 lambdas (z-lists = 79th/80th)" | tee -a "$ROOT/logs/f81.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT_A/colorcond_best.pth" \
  --tag f81deepband_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_f81_isoq.log" 2>&1
echo "[$(date)] isoq rc=$?" | tee -a "$ROOT/logs/f81.log"
$PY eval_fa_finez.py --model-path "$OUT_A/colorcond_best.pth" \
  --z-list 80 85 90 95 100 105 110 111 112 113 114 115 116 117 118 119 120 \
  --tag f81deepband_finez_450 --device-id $GPU \
  > "$ROOT/logs/eval_f81_finez_450.log" 2>&1
echo "[$(date)] finez450 rc=$?" | tee -a "$ROOT/logs/f81.log"
$PY eval_fa_finez.py --model-path "$OUT_A/colorcond_best.pth" \
  --z-list 55 60 65 70 75 78 79 80 82 84 86 88 90 92 94 96 98 100 \
  --wl 638 --tag f81deepband_finez_638 --device-id $GPU \
  > "$ROOT/logs/eval_f81_finez_638.log" 2>&1
echo "[$(date)] finez638 rc=$?" | tee -a "$ROOT/logs/f81.log"
$PY eval_fa_finez.py --model-path "$OUT_A/colorcond_best.pth" \
  --z-list 65 70 75 80 85 90 92 94 96 97 98 99 100 102 104 106 108 110 \
  --wl 520 --tag f81deepband_finez_520 --device-id $GPU \
  > "$ROOT/logs/eval_f81_finez_520.log" 2>&1
echo "[$(date)] finez520 rc=$?" | tee -a "$ROOT/logs/f81.log"

echo "[$(date)] F-81 arm B eval: cross-val coverage matrices (8 specialists)" | tee -a "$ROOT/logs/f81.log"
for Z in 78 82 86 90 95 100 105 110; do
  $PY f81_pt_crossval.py --pt "$ROOT/experiments/f81_pt${Z}" \
    --device-id $GPU \
    > "$ROOT/logs/eval_f81_pt${Z}_crossval.log" 2>&1
  echo "[$(date)] pt${Z} crossval rc=$?" | tee -a "$ROOT/logs/f81.log"
done

echo "[$(date)] F-81 Adam anchor: K=200 per-grid-point (8 deep points)" | tee -a "$ROOT/logs/f81.log"
$PY f81_adam_anchor.py --device-id $GPU \
  > "$ROOT/logs/eval_f81_adam_anchor.log" 2>&1
echo "[$(date)] adam anchor rc=$? -> $ROOT/data/f81_adam_anchor.json" | tee -a "$ROOT/logs/f81.log"

echo "[$(date)] F-81 full pipeline complete" | tee -a "$ROOT/logs/f81.log"
