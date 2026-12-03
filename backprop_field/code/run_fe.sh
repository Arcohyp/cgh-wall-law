#!/usr/bin/env bash
# [78th card] F-e fresh-field retrain: F-a verbatim + the one-line epoch fix
# (train_fa.py now increments epoch -> 20 distinct RNG streams = true 20k
# fresh (field,z,lambda) samples instead of 1000 cycled 20x).
# Registered in docs/05 (78th card). GPU 0, serial after the F-b pipeline.
# Pipeline: train -> regression gate (frozen control) -> iso-q dual scan.
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
OUT=$ROOT/experiments/fa_fresh_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth
mkdir -p "$OUT" "$ROOT/logs" "$ROOT/data"

echo "[$(date)] F-e train start (GPU$GPU, 20k steps, cond, epoch-fix)" | tee -a "$ROOT/logs/fe.log"
$PY train_fa.py --arch cond \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 \
  --seed 42 --device-id $GPU --output-dir "$OUT" \
  > "$ROOT/logs/train_fe.log" 2>&1
echo "[$(date)] F-e train rc=$?" | tee -a "$ROOT/logs/fe.log"

if [ ! -f "$OUT/colorcond_best.pth" ]; then
  echo "[$(date)] F-e VOID (no best checkpoint)" | tee -a "$ROOT/logs/fe.log"
  exit 1
fi

echo "[$(date)] F-e regression gate: frozen control re-measure" | tee -a "$ROOT/logs/fe.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r78 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r78_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r78.json" | tee -a "$ROOT/logs/fe.log"

echo "[$(date)] F-e iso-q scan (dual readout)" | tee -a "$ROOT/logs/fe.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fa_fresh_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_fe_isoq.log" 2>&1
echo "[$(date)] F-e iso-q scan rc=$? -> $ROOT/data/isoq_fa_fresh_lib.json" | tee -a "$ROOT/logs/fe.log"

echo "[$(date)] F-e fine z-scan z=111-119 @450 (onset check vs 77th)" | tee -a "$ROOT/logs/fe.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --tag fa_fresh_finez_450 --device-id $GPU \
  > "$ROOT/logs/eval_fe_finez.log" 2>&1
echo "[$(date)] F-e fine z-scan rc=$? -> $ROOT/data/isoq_fa_fresh_finez_450.json" | tee -a "$ROOT/logs/fe.log"
