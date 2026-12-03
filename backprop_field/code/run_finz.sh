#!/usr/bin/env bash
# [77th card] fine z-scan of the F-a checkpoint at 450nm (z=111-119, 9 pts),
# em primary caliber. Registered in docs/05 (77th; 补遗 #1 amended timing to
# run concurrent with F-b -- full scan ~1 min GPU). The 2026-11-29 scans were
# executed directly (data/isoq_fa_finez_450.json); this wrapper is kept as the
# reproducible launch path.
set -u
ROOT=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
PY=/home/<USER>/.conda/envs/asm_hologram/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/code"
GPU=0
CKPT=$ROOT/experiments/fa_fusion_s42/colorcond_best.pth
mkdir -p "$ROOT/logs" "$ROOT/data"

echo "[$(date)] 77th fine z-scan start (GPU$GPU)" | tee -a "$ROOT/logs/finz.log"
$PY eval_fa_finez.py --model-path "$CKPT" \
  --tag fa_finez_450 --device-id $GPU --progress \
  > "$ROOT/logs/eval_finez.log" 2>&1
echo "[$(date)] fine z-scan rc=$? -> $ROOT/data/isoq_fa_finez_450.json" | tee -a "$ROOT/logs/finz.log"
