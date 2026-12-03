#!/usr/bin/env bash
# [80th card] post-train evaluation pipeline (training done 12-01 22:47,
# best ckpt at step 32000, grad-guard skipped 0 batches).
# Pipeline: regression gate r80 -> iso-q scan -> fine z-scan 3 lambdas.
# Judged per docs/05 80th pre-registered buckets (band / deep / guard).
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
OUT=$ROOT/experiments/f80_budget_s42
CTRL=/mnt/sda/<USER>/hologram_task/expanded_work/conditional_asm_exp/experiments/rev_m3_frequency_s42/colorcond_best.pth

echo "[$(date)] F-80 regression gate: frozen control re-measure" | tee -a "$ROOT/logs/f80_eval.log"
$PY eval_isoq_r2.py --arch freq --kernel lib \
  --model-path "$CTRL" \
  --tag regress_gate_r80 --device-id $GPU --record-em \
  > "$ROOT/logs/eval_r80_gate.log" 2>&1
echo "[$(date)] gate rc=$? -> $ROOT/data/isoq_regress_gate_r80.json" | tee -a "$ROOT/logs/f80_eval.log"

echo "[$(date)] F-80 iso-q scan (dual readout, tag fa_budget_lib)" | tee -a "$ROOT/logs/f80_eval.log"
$PY eval_isoq_r2.py --arch rfield --kernel lib \
  --model-path "$OUT/colorcond_best.pth" \
  --tag fa_budget_lib --device-id $GPU --record-em --progress \
  > "$ROOT/logs/eval_f80_isoq.log" 2>&1
echo "[$(date)] F-80 iso-q rc=$? -> $ROOT/data/isoq_fa_budget_lib.json" | tee -a "$ROOT/logs/f80_eval.log"

echo "[$(date)] F-80 fine z-scan 3 lambdas (z-lists identical to 79th)" | tee -a "$ROOT/logs/f80_eval.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 80 85 90 95 100 105 110 111 112 113 114 115 116 117 118 119 120 \
  --tag fa_budget_finez_450 --device-id $GPU \
  > "$ROOT/logs/eval_f80_finez_450.log" 2>&1
echo "[$(date)] finez450 rc=$?" | tee -a "$ROOT/logs/f80_eval.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 55 60 65 70 75 78 79 80 82 84 86 88 90 92 94 96 98 100 \
  --wl 638 --tag fa_budget_finez_638 --device-id $GPU \
  > "$ROOT/logs/eval_f80_finez_638.log" 2>&1
echo "[$(date)] finez638 rc=$?" | tee -a "$ROOT/logs/f80_eval.log"
$PY eval_fa_finez.py --model-path "$OUT/colorcond_best.pth" \
  --z-list 65 70 75 80 85 90 92 94 96 97 98 99 100 102 104 106 108 110 \
  --wl 520 --tag fa_budget_finez_520 --device-id $GPU \
  > "$ROOT/logs/eval_f80_finez_520.log" 2>&1
echo "[$(date)] finez520 rc=$?" | tee -a "$ROOT/logs/f80_eval.log"

echo "[$(date)] F-80 eval pipeline complete" | tee -a "$ROOT/logs/f80_eval.log"
