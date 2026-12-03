#!/usr/bin/env bash
# [79th card] q-extension main card: Q_MIN 52,250 -> 36,000, training
# distribution paved below the zero-training decodable boundary (q*~49.8k).
# Hardening = 78-ter revised clause (grad-norm finite guard + npcc Var==0
# graph exclusion + grad-clip 1.0). Registered in docs/05 (79th).
# Pipeline: train -> regression gate r79 -> iso-q -> fine scan 3 lambdas.
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=3
OUT=$ROOT/experiments/f79_qext_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth
mkdir -p "$OUT" "$ROOT/logs" "$ROOT/data"

echo "[$(date)] F-79 q-ext train start (GPU$GPU, 20k steps, cond, q-min 36000, guards on)" | tee -a "$ROOT/logs/f79.log"
$PY train_fa.py --arch cond \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 --grad-clip 1.0 \
  --q-min 36000 \
  --seed 42 --device-id $GPU --output-dir "$OUT" \
  > "$ROOT/logs/train_f79.log" 2>&1
echo "[$(date)] F-79 train rc=$?" | tee -a "$ROOT/logs/f79.log"

if [ ! -f "$OUT/colorcond_best.pth" ]; then
  echo "[$(date)] F-79 VOID (no best checkpoint)" | tee -a "$ROOT/logs/f79.log"
  exit 1
fi

echo "[$(date)] F-79 regression gate: frozen control re-measure" | tee -a "$ROOT/logs/f79.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r79 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r79_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r79.json" | tee -a "$ROOT/logs/f79.log"

echo "[$(date)] F-79 iso-q scan (dual readout)" | tee -a "$ROOT/logs/f79.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fa_qext_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_f79_isoq.log" 2>&1
echo "[$(date)] F-79 iso-q rc=$? -> $ROOT/data/isoq_fa_qext_lib.json" | tee -a "$ROOT/logs/f79.log"

echo "[$(date)] F-79 fine z-scan 3 lambdas (onset migration)" | tee -a "$ROOT/logs/f79.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 80 85 90 95 100 105 110 111 112 113 114 115 116 117 118 119 120 \
  --tag fa_qext_finez_450 --device-id $GPU \
  > "$ROOT/logs/eval_f79_finez_450.log" 2>&1
echo "[$(date)] finez450 rc=$?" | tee -a "$ROOT/logs/f79.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 55 60 65 70 75 78 79 80 82 84 86 88 90 92 94 96 98 100 \
  --wl 638 --tag fa_qext_finez_638 --device-id $GPU \
  > "$ROOT/logs/eval_f79_finez_638.log" 2>&1
echo "[$(date)] finez638 rc=$?" | tee -a "$ROOT/logs/f79.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 65 70 75 80 85 90 92 94 96 97 98 99 100 102 104 106 108 110 \
  --wl 520 --tag fa_qext_finez_520 --device-id $GPU \
  > "$ROOT/logs/eval_f79_finez_520.log" 2>&1
echo "[$(date)] finez520 rc=$?" | tee -a "$ROOT/logs/f79.log"

echo "[$(date)] F-79 pipeline complete" | tee -a "$ROOT/logs/f79.log"
