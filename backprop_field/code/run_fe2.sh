#!/usr/bin/env bash
# [78-bis card] F-e2 grad-clip arm: F-e registered recipe verbatim + --grad-clip 1.0.
# Single variable = clipping. Pathfinder for the 79th q-extension main card
# (fresh streams NaN'd at step 6000 in the 78th card; clip must carry 20k).
# Registered in docs/05 (78-bis). GPU 0. Pipeline: train -> gate -> iso-q -> fine scan.
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
OUT=$ROOT/experiments/fe2_clip_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth
mkdir -p "$OUT" "$ROOT/logs" "$ROOT/data"

echo "[$(date)] F-e2 train start (GPU$GPU, 20k steps, cond, epoch-fix, grad-clip 1.0)" | tee -a "$ROOT/logs/fe2.log"
$PY train_fa.py --arch cond \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 --grad-clip 1.0 \
  --seed 42 --device-id $GPU --output-dir "$OUT" \
  > "$ROOT/logs/train_fe2.log" 2>&1
echo "[$(date)] F-e2 train rc=$?" | tee -a "$ROOT/logs/fe2.log"

if [ ! -f "$OUT/colorcond_best.pth" ]; then
  echo "[$(date)] F-e2 VOID (no best checkpoint)" | tee -a "$ROOT/logs/fe2.log"
  exit 1
fi

echo "[$(date)] F-e2 regression gate: frozen control re-measure" | tee -a "$ROOT/logs/fe2.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r78bis --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r78bis_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r78bis.json" | tee -a "$ROOT/logs/fe2.log"

echo "[$(date)] F-e2 iso-q scan (dual readout)" | tee -a "$ROOT/logs/fe2.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fa_clip_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_fe2_isoq.log" 2>&1
echo "[$(date)] F-e2 iso-q scan rc=$? -> $ROOT/data/isoq_fa_clip_lib.json" | tee -a "$ROOT/logs/fe2.log"

echo "[$(date)] F-e2 fine z-scan z=111-119 @450 (onset check vs 77th)" | tee -a "$ROOT/logs/fe2.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --tag fa_clip_finez_450 --device-id $GPU \
  > "$ROOT/logs/eval_fe2_finez.log" 2>&1
echo "[$(date)] F-e2 fine z-scan rc=$? -> $ROOT/data/isoq_fa_clip_finez_450.json" | tee -a "$ROOT/logs/fe2.log"
