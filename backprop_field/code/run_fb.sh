#!/usr/bin/env bash
# [76th card] F-b conditioner ablation: RFieldNoCondModel (43,328 params) on
# the verbatim F-a recipe. Registered in docs/05 (76th card). GPU 0.
# AFTER training: regression gate on the frozen control FIRST, then iso-q scan
# with --record-em (dual readout). Primary criterion is em caliber
# (pre-registered: em-in-loss is constructurally incompatible with plain).
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
OUT=$ROOT/experiments/fb_nocond_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth
mkdir -p "$OUT" "$ROOT/logs" "$ROOT/data"

echo "[$(date)] F-b train start (GPU$GPU, 20k steps, nocond)" | tee -a "$ROOT/logs/fb.log"
$PY train_fa.py --arch nocond \
  --total-steps 20000 --num-train 1000 --num-valid 15 \
  --mse-weight 2.0 --npcc-weight 1.0 \
  --seed 42 --device-id $GPU --output-dir "$OUT" \
  > "$ROOT/logs/train_fb.log" 2>&1
echo "[$(date)] F-b train rc=$?" | tee -a "$ROOT/logs/fb.log"

if [ ! -f "$OUT/colorcond_best.pth" ]; then
  echo "[$(date)] F-b VOID (no best checkpoint)" | tee -a "$ROOT/logs/fb.log"
  exit 1
fi

echo "[$(date)] F-b regression gate: frozen control re-measure" | tee -a "$ROOT/logs/fb.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r76 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r76_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r76.json" | tee -a "$ROOT/logs/fb.log"

echo "[$(date)] F-b iso-q scan (dual readout)" | tee -a "$ROOT/logs/fb.log"
$PY eval_isoq_r2.py --arch rfield_nocond --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fb_nocond_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_fb_isoq.log" 2>&1
echo "[$(date)] F-b iso-q scan rc=$? -> $ROOT/data/isoq_fb_nocond_lib.json" | tee -a "$ROOT/logs/fb.log"
