#!/bin/bash
# cgh-wall-law R0 卡：白名单导出脚本（在服务器上跑）
# 用法：cd /mnt/sda/<USER>/hologram_task/expanded_work && bash code/export_repo.sh
# 产出：/mnt/sdb/<USER>/repo_export/cgh-wall-law/（rsync 到本地 repo 后再 git add）
# 纪律（REPO_PLAN.md 三条硬纪律）：体积 ≤100MB；数字程序化注入；commit 按实验号。

set -euo pipefail

# ---- 0. 路径约定 ----
SRC_QCOND=/mnt/sda/<USER>/hologram_task/expanded_work/qcond_wall_avoidance
SRC_BACK=/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding
OUT=/mnt/sdb/<USER>/repo_export/cgh-wall-law
mkdir -p "$OUT/wall_law/data" "$OUT/wall_law/analyze" "$OUT/wall_law/docs" \
         "$OUT/backprop_field/data" "$OUT/backprop_field/code"

# ---- 1. wall_law/：墙定律线判决素材 ----
# 1a. 判决级 data JSON（白名单，~26M）
WALL_DATA=(
    qwall_loo_validation.json
    bandwidth_robust_verdict.json
    lambdascan_merged_11lam.json
    speed_anchor_probe_packed.json
)
for f in "${WALL_DATA[@]}"; do
    find "$SRC_QCOND/data" -name "$f" -exec cp {} "$OUT/wall_law/data/" \;
done
# 1b. isoq 系列（博客 19 个 JSON 的原始出处，含 finez 三波长）
for f in "$SRC_QCOND"/data/isoq_*.json "$SRC_BACK"/data/isoq_*.json; do
    cp "$f" "$OUT/wall_law/data/" 2>/dev/null || true
done
# 1c. backprop 线判决 JSON（f79/f80/条件器归因）
BACK_PROP_JSON=(
    p0i_eval_direct.json
    p0g_kernel_attribution.json
)
for f in "${BACK_PROP_JSON[@]}"; do
    find "$SRC_QCOND/data" "$SRC_BACK/data" -name "$f" -exec cp {} "$OUT/wall_law/data/" \;
done

# ---- 2. backprop_field/：反传场线 ----
# 2a. 判决 JSON（白名单）
BACK_DATA=(
    isoq_fa_finez_450.json isoq_fa_finez_520.json isoq_fa_finez_638.json
    isoq_fa_qext_finez_450.json isoq_fa_qext_finez_520.json isoq_fa_qext_finez_638.json
    isoq_fa_qext_lib.json isoq_fa_fusion_lib.json
    isoq_fa_clip_lib.json isoq_fa_fresh_lib.json
    isoq_sgwn_finez_450.json isoq_sgwn_finez_520.json isoq_sgwn_finez_638.json
    p0i_eval_direct.json p0g_kernel_attribution.json
)
for f in "${BACK_DATA[@]}"; do
    find "$SRC_BACK/data" "$SRC_QCOND/data" -name "$f" -exec cp {} "$OUT/backprop_field/data/" \;
done
# 2b. 训练/评测脚本（核心代码入 repo）
for f in train_fa.py eval_fa_finez.py verdict_fa.py; do
    find "$SRC_BACK/code" -name "$f" -exec cp {} "$OUT/backprop_field/code/" \;
done
# 2c. 运行脚本（run_fxx.sh = 预登记卡）
for f in "$SRC_BACK"/code/run_f*.sh; do
    cp "$f" "$OUT/backprop_field/code/" 2>/dev/null || true
done
# 2d. 实验 config（用户拍板：随卡入库）
for d in f79_qext_s42 f80_budget_s42; do
    if [ -d "$SRC_BACK/experiments/$d" ]; then
        mkdir -p "$OUT/backprop_field/experiments/$d"
        find "$SRC_BACK/experiments/$d" -maxdepth 1 -name "*.json" \
            -exec cp {} "$OUT/backprop_field/experiments/$d/" \;
    fi
done

# ---- 3. wall_law/docs：预登记纪律展示品 ----
cp "$SRC_BACK/docs/05_experiment_log.md" "$OUT/wall_law/docs/" 2>/dev/null || \
    cp "$SRC_QCOND/docs/05_experiment_log.md" "$OUT/wall_law/docs/"
cp "$SRC_QCOND/docs/06_key_conclusions.md" "$OUT/wall_law/docs/"

# ---- 4. 复核与体积报告 ----
echo "==== 导出完成，体积报告 ===="
du -sh "$OUT"
du -sh "$OUT"/* | sort -rh
find "$OUT" -size +5M -exec ls -lh {} \; 2>/dev/null || echo "无 >5M 单文件 ✓"
echo "文件数：$(find "$OUT" -type f | wc -l)"
