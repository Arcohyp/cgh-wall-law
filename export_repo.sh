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
# 1a. 判决级 data JSON（白名单，06 全引用 + 基础项）
WALL_DATA=(
    _crossval.json
    _guard.json
    _probe.json
    _speed.json
    adam_zscan_blue.json
    band_phase_corr_probe.json
    bandwidth_probe.json
    bandwidth_robust_refine.json
    bandwidth_robust_verdict.json
    bandwidth_verdict.json
    bank_envelope_big.json
    bank_envelope_fine.json
    bench_h2h_speed.json
    bestofk_probe.json
    bestofk_smoke.json
    clam_floor.json
    clam_gate.json
    clam_m1920.json
    clam_m3.json
    cpu_speed_probe_packed.json
    delivery_cert_2w.json
    edof_gateb.json
    edof_group_probe.json
    edof_group_verdict.json
    edof_maxmin_complex.json
    edof_multiprobe.json
    edof_smoke.json
    edof_summary.json
    emit_spectrum_floorsweep.json
    emit_spectrum_probe.json
    eval_results.json
    f81_adam_anchor.json
    fast_impl_gate.json
    fhd8_gate_adam.json
    fhd8_verdict.json
    fillfactor_probe.json
    fillfactor_verdict.json
    history.json
    isoq_f81deepband_lib.json
    isoq_regress_freq_lib.json
    isoq_regress_gate_r81.json
    isoq_sgwn_h2h_lib.json
    joint_alloc_probe.json
    joint_alloc_verdict.json
    lambdascan_merged_11lam.json
    lamc_near.json
    m1920_gate_adam.json
    m1920_pitch.json
    nearfield_prescription.json
    nearscan_summary.json
    net_probe_verdict.json
    np18_gate_adam.json
    np18_pitch.json
    qcanon_inband_pairs.json
    qcanon_physical_summary.json
    qwall_loo_validation.json
    reencode_probe.json
    refine_layer_probe.json
    refine_probe.json
    refine_probe_smallk.json
    relay_prescription.json
    sfo_lamforce_probe.json
    smallk_pareto.json
    speed_anchor_probe.json
    speed_anchor_probe_packed.json
    speed_engineering_probe.json
    sq2160_gate_adam.json
    stitched_scheme.json
    summary.json
    third_window_verdict.json
    unrolledU_speed.json
    unrolled_alphahead_verdict.json
    unrolled_detach_audit.json
    unrolled_identity_preflight.json
    unrolled_k20_verdict.json
    unrolled_k20_verdict_v2.json
    unrolled_through_verdict.json
    unrolled_wcond_verdict.json
    verdict.json
    verdict_f81.json
    verdict_f82.json
    wall_bandwidth_audit.json
    wall_shape_read.json
)

for f in "${WALL_DATA[@]}"; do
    find "$SRC_QCOND/data" "$SRC_BACK/data" -name "$f" -exec cp {} "$OUT/wall_law/data/" \;
    # 兜底：06 引用但 qcond/backprop 两源都没有的，去 expanded_work 全局找（排除 eval_results 噪声目录）
    if ! [ -e "$OUT/wall_law/data/$f" ]; then
        find "${SRC_QCOND%/qcond_wall_avoidance}" -maxdepth 4 -name "$f" -not -path '*/eval_results/*' -exec cp {} "$OUT/wall_law/data/" \; 2>/dev/null || true
    fi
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
    m1j_adam_nearwall.json m1l_caliber_wall.json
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

# ---- 3. wall_law/docs：预登记纪律展示品 + 通俗入口层（07/09/10/13）----
cp "$SRC_BACK/docs/05_experiment_log.md" "$OUT/wall_law/docs/" 2>/dev/null || \
    cp "$SRC_QCOND/docs/05_experiment_log.md" "$OUT/wall_law/docs/"
cp "$SRC_QCOND/docs/06_key_conclusions.md" "$OUT/wall_law/docs/"
# 06 引用的配套文档：代号总表 / 结论金字塔（通俗入口）/ 抽卡池 / 墙定律成篇
for doc in 07_codenames.md 09_conclusion_pyramid.md 10_gacha_pool.md 13_wall_law_delivery.md; do
    cp "$SRC_QCOND/docs/$doc" "$OUT/wall_law/docs/" 2>/dev/null || \
        cp "$SRC_BACK/docs/$doc" "$OUT/wall_law/docs/" 2>/dev/null || true
done

# ---- 4. 复核与体积报告 ----
echo "==== 导出完成，体积报告 ===="
du -sh "$OUT"
du -sh "$OUT"/* | sort -rh
find "$OUT" -size +5M -exec ls -lh {} \; 2>/dev/null || echo "无 >5M 单文件 ✓"
echo "文件数：$(find "$OUT" -type f | wc -l)"
