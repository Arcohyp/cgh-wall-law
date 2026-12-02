# cgh-wall-law

**CGH 深度网络撞上的墙，是一条可预测的定律，而不是玄学。**

定量全息深度网络在足够深、足够宽谱的传播条件下会突然崩溃。崩溃点不是玄学——它落在
q = λ·z 的一个可预测窄带上：q_wall ≈ 56250–57420 nm·mm（κ = 1.1331，
31 设备/构型腿 leave-one-out 验证，29/31 过阈，残差 < 1 mm）。

## 90 秒看完

| 声明 | 数字 | 证据（clone 后可复算） |
|---|---|---|
| 墙的位置可以预测 | κ = 1.1331，LOO 29/31 过，残差 < 1 mm | `wall_law/data/qwall_loo_validation.json` |
| 同一任务带内 vs 覆盖扩展 | 34.699 → 30.098 dB（Δ+4.600） | `blog/data/isoq_fa_fusion_lib.json` + `isoq_fa_qext_lib.json` |
| 5× 预算也买不动墙（容量边界坐实） | 30.098 → 30.165 dB（+0.066），深区/onset 分毫未动 | `blog/data/isoq_fa_budget_lib.json` + `verdict_f80.json` |
| 深区不是死区 |  z=90 买回 +7.52 dB（12.7 → 20.2，5× 预算再买 +0.0）| `blog/data/isoq_fa_qext_finez_450.json` |
| 速度不掉 | 20 步 Adam ≈ 167 ms/图 | `wall_law/data/speed_anchor_probe_packed.json` |

> 完整故事线（9 节中文博客，63 个悬停溯源点，每个数字悬停可见数据出处）：
> **[https://arcohyp.github.io/cgh-wall-law/](https://arcohyp.github.io/cgh-wall-law/)**（在线渲染，GitHub Pages）

## 复算

```bash
# 1. 墙定律 LOO 验证
python wall_law/analyze/qwall_loo_validation.py
# 2. 带宽稳健性判决
python wall_law/analyze/bandwidth_robust_verdict.py
# 3. 11 波长扫描合并
python wall_law/analyze/lambdascan_merge_verdict.py
# 4. README/博客数字重注入（家规 4）
python build_readme.py && python blog/build_blog.py
```

## 怎么判断你的网络有没有墙（5 分钟自查）

墙的判据是一个量：**q = λ·z**（波长 × 传播距离，单位 nm·mm），对照理论极限
**q_N = N·p²**（网格宽度 × 像素间距²，nm·mm）。步骤：

1. **扫描**：固定 λ，沿 z 从近到远逐步测 em-PSNR（或直接扫 q）——本仓库的
   `backprop_field/code/eval_fa_finez.py` 可以套用，`--z-list` 和 `--wl-nm` 换成你自己的网格；
2. **找 onset**：读数第一次跌破 25 dB（em 口径）的 z 位置，换算成 q = λ·z；
3. **对照墙带**：先算你的 q_N = N·p²（4K / 3.6 μm 举例：q_N ≈ 49,766），
   再乘家族系数 κ（条件器家族 1.1331，小节距保守值 1.049，encoder 型 ≈ 1.00）。
   若你的 onset q / q_N 落在 κ 带上（跨波长按 q 对齐散布 < 1%），你撞的就是这面墙——
   该用第 7 节交付配方（模型库）或预算恢复，而不是加参数。

对跨组复现的三点口径约定（对齐我们的读数）：

- **em（error-map）口径**：PSNR 在误差图（error-map）上计算，不是全图直接算——
  全图口径会把误差摊薄，把悬崖“量没”；
- **诚实掩模**：评测时频域掩模随 z 如实移动，不冻结在训练口径——冻结口径
  读出的是记忆而非外推（同一权重两种口径差 26.3 dB，见博客第 6 节）；
- **onset 判据**：em-PSNR ≥ 25 dB 为可用线，第一次跌破处为墙的位置。

一句话：**任意 CGH 网络进场前，用 eval 脚本扫一条 q 线，onset q / q_N 是否落在
κ 带上，一眼判定。** 这套判据（含扫描、onset、口径约定）全部在
`backprop_field/code/` 与 `wall_law/analyze/` 中，clone 即用。

## 仓库结构

```
blog/            中文技术博客（GitHub Pages 门面）+ 19 个判决 JSON + 单命令重建脚本
wall_law/        墙定律线：data（59 判决 JSON）/ analyze（4 复算脚本）/ docs（05 实验日志 + 06 结论）
backprop_field/  反传场线：code（10 训练评测脚本，含 run_f79/f80 预登记卡）+ data + f79/f80 config
```

## 预登记纪律

每个实验判决之前，判据先写死在 `wall_law/docs/05_experiment_log.md`（先于出数）。
commit 按实验号组织——**git history = 公开实验日志**。判决 JSON 全部可由 analyze/ 脚本复算。
推送标准与检查单见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 引用

**本判决所评网络家族的训练代码**（同作者前置仓库）：

- [Arcohyp/conditional-asm-cgh](https://github.com/Arcohyp/conditional-asm-cgh)——
  “Lightweight complex-valued U-Net CGH”（Optics Express 2026）官方代码，
  [DOI: 10.1364/OE.610780](https://doi.org/10.1364/OE.610780)。本仓库的墙定律
  判决（κ 家族带、80th 容量边界、交付配方）均在该条件器网络家族上完成；
  想从零复现训练，从那边开始。

**第三方权重**（外部对照）：

- [YananZhang1030/SGWN-Encoder](https://github.com/YananZhang1030/SGWN-Encoder)（SGWN-Encoder, 2026）：
  本仓库第 6 节外部对照所用官方权重来源。我们只做诚实口径评测，发布方数字以其论文原文为准。
- 评测约定差异（冻结掩模 vs 诚实掩模，26.3 dB）见博客第 6 节「同一权重，两种尺子」。

## License

- 代码（.py/.sh）：**MIT**（[LICENSE](LICENSE)）
- 博客文字 / 图表 / 文档：**CC BY 4.0**（[LICENSE-CC](LICENSE-CC)）
