#!/usr/bin/env bash
# [75th card] F-a fusion arm: R1 arch + online random fields + q-stratified
# sampling + em loss, 20k steps. GPU 0.
# AFTER training: regression gate on the frozen control FIRST, then iso-q scan
# with --record-em (dual readout, 74th-card caliber).
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
OUT=$ROOT/experiments/fa_fusion_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth
mkdir -p "$OUT" "$ROOT/logs" "$ROOT/data"

echo "[$(date)] F-a train start (GPU$GPU, 20k steps)" | tee -a "$ROOT/logs/fa.log"
$PY train_fa.py \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 \
  --seed 42 --device-id $GPU --output-dir "$OUT" \
  > "$ROOT/logs/train_fa.log" 2>&1
echo "[$(date)] F-a train rc=$?" | tee -a "$ROOT/logs/fa.log"

if [ ! -f "$OUT/colorcond_best.pth" ]; then
  echo "[$(date)] F-a VOID (no best checkpoint)" | tee -a "$ROOT/logs/fa.log"
  exit 1
fi

echo "[$(date)] F-a regression gate: frozen control re-measure" | tee -a "$ROOT/logs/fa.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r75 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r75_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r75.json" | tee -a "$ROOT/logs/fa.log"

echo "[$(date)] F-a iso-q scan (dual readout)" | tee -a "$ROOT/logs/fa.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fa_fusion_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_fa_isoq.log" 2>&1
echo "[$(date)] F-a iso-q scan rc=$? -> $ROOT/data/isoq_fa_fusion_lib.json" | tee -a "$ROOT/logs/fa.log"
