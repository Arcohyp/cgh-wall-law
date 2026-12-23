# cgh-wall-law

**全息图一拿近，画质会在某一处突然崩掉；崩在哪，可以提前算出来。**

三篇中文博客讲完：墙在哪、怎么绕过去、离得再近会怎样。更反直觉的是，不管有没有把距离和波长告诉网络（条件化），四家做法不同的开源网络都在同一个位置倒下。每个数字都能点开看到数据出处，clone 下来就能复算。

> **English abstract.** Feed-forward neural networks for computer-generated holography (CGH) collapse at a predictable boundary: the reconstruction-quality "wall" sits at q\* = L·p (aperture × pixel pitch), where the carrier frequency the target demands crosses the Nyquist limit of the SLM sampling grid. Conditioned on distance/wavelength or not, four independent open-source implementations spanning eight years of architectures hit the same spot — the wall is geometry, not training. This repository archives the complete preregistered evidence chain (the wall's position law and carrier-ceiling mechanism, a delivery recipe that routes around it with low-frequency encoding, and the near-field limits) as three Chinese blog posts with per-number data provenance and one-command reproduction. Archived snapshot: [Zenodo DOI 10.5281/zenodo.25312808](https://doi.org/10.5281/zenodo.25312808).

<p align="center">
  <a href="https://arcohyp.github.io/cgh-wall-law/"><img src="blog/assets/badge_read_online.svg" width="268" alt="在线阅读三篇博客 · GitHub Pages"></a>
  <a href="https://doi.org/10.5281/zenodo.25312808"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25312808.svg" alt="DOI: 10.5281/zenodo.25312808"></a>
</p>

<table align="center"><tr>
<td align="center" width="33%">
  <a href="https://arcohyp.github.io/cgh-wall-law/wall/"><img src="blog/assets/card_wall.svg" width="300" alt="四家开源网络，撞同一面墙"></a><br>
  <b><a href="https://arcohyp.github.io/cgh-wall-law/wall/">篇一 · 墙在哪</a></b><br>
  <sub>别人的网络也撞同一面墙：墙不认网络，认几何</sub>
</td>
<td align="center" width="33%">
  <a href="https://arcohyp.github.io/cgh-wall-law/delivery/"><img src="blog/assets/card_delivery.svg" width="300" alt="换种编码，补回原本崩掉的那段距离"></a><br>
  <b><a href="https://arcohyp.github.io/cgh-wall-law/delivery/">篇二 · 怎么绕过去</a></b><br>
  <sub>换一种编码，把原本崩掉的那段距离稳住</sub>
</td>
<td align="center" width="33%">
  <a href="https://arcohyp.github.io/cgh-wall-law/nearfield/"><img src="blog/assets/card_nearfield.svg" width="300" alt="离得再近，四道极限线"></a><br>
  <b><a href="https://arcohyp.github.io/cgh-wall-law/nearfield/">篇三 · 还能多近</a></b><br>
  <sub>离得再近会怎样？四条极限线画在图上</sub>
</td>
</tr></table>

<p align="center">
  <img src="blog/assets/wall_one_fig.svg" width="660" alt="一图看全系列：换编码后的网络稳住常用距离、原网络在墙前坠下、更近处的极限">
</p>
<p align="center"><sub><b>一图看全系列</b>（同一波长，横轴是距离）：绿线 = 换编码后的单权重网络（篇二主角）；灰线 = 原网络在墙前坠下（篇一）；左侧虚线 = 更近处的失效与逐张调参的极限（篇三）。图由 <code>make_readme_fig.py</code> 从判决 JSON 程序化生成，三张卡片缩略图由 <code>make_readme_cards.py</code> 生成。</sub></p>

## 90 秒看完

| 声明 | 数字 | 证据（clone 后可复算） |
|---|---|---|
| 墙的位置可以预测 | κ = 1.1331，LOO 29/31 过，残差 < 1 mm | `wall_law/data/qwall_loo_validation.json` |
| 同一任务带内 vs 覆盖扩展 | 34.699 → 30.098 dB（Δ+4.600） | `blog/data/isoq_fa_fusion_lib.json` + `isoq_fa_qext_lib.json` |
| 5× 预算也买不动墙（容量边界坐实） | 30.098 → 30.165 dB（+0.066），深区/onset 分毫未动，best ckpt @32k | `blog/data/isoq_fa_budget_lib.json` + `verdict_f80.json` |
| 深区不是死区 | z=90 买回 +7.52 dB（12.7 → 20.2） | `blog/data/isoq_fa_qext_finez_450.json` |
| 深区交付：f90 深区网络直读 | z=90/100/110 均值 30.5 dB、全扫 min 29.9、四条周期沟全消除（沟点+右肩 30+） | `blog/data/verdict_f90.json` |
| f90 直读超 Adam 精修 | 8 深区点全部超过 K=200 精修 +1.7~+3.3 dB——Adam 从必需降为可选 | `blog/data/f90_delivery_eval.json` |
| f90 单权重全带 + 速度 | q∈[31.5k,135k] 全段 ≥25（近至 z=70 读 25.8）、packed3x 9.8 ms/图 | `blog/data/isoq_f90_fullband_lo.json` + `f90_packed_speed.json` |
| 锯齿判真（跨口径审计） | 它的模型我方口径 4 沟全零（range 1.4 dB）；我方窄域网 4 条等间隔 9 mm 沟（7.2–9.0 dB）四重口径全复现 | `wall_law/data/verdict_f83.json` |
| 药方跨框架不奏效 | 窄域微调喂进它的训练框架：em-onset 111 纹丝不动（基线 111）、深区 11.9 dB、带内遗忘 0.38 dB；其原口径深区反掉 ~3 dB | `wall_law/data/verdict_f84.json` |
| 同一结果换评价标准（如何复现+哪个是真） | 同一组 200 步逐图解：锁死能量读 7.2 dB、允许归一化读 30.9 dB（差 23.7）；逐图优化 z=80→50 平滑 29.7→26.5 无墙——允许曝光归一化才是泛化真值 | `blog/data/verdict_caliber.json` + `backprop_field/data/m1l_caliber_wall.json` |
| 速度不掉 | 20 步 Adam ≈ 167 ms/图 | `wall_law/data/speed_anchor_probe_packed.json` |

> 三篇博客共 218 个悬停溯源点，每个数字悬停可见数据出处；仓库内也可直接打开 [篇一](blog/wall/index.html) / [篇二](blog/delivery/index.html) / [篇三](blog/nearfield/index.html)。

## 结论速查

全部结论的真源：[wall_law/docs/06_key_conclusions.md](wall_law/docs/06_key_conclusions.md)——69 条 C 条目、
7 条故事线归并（墙的定位 / 排除账 / 机制与绕过 / wrapper 兴衰 / bank 与算力交付 / 器件几何三部曲 / 负结果收尾）。
每条 = 陈述 + 锚点读数（可复算）+ 所以呢。几条最硬的：

- **C4 墙定律**：q_wall ≈ max(0.82–0.90 × 带下界, q* = m·pitch² 地板)；mask 开区墙被器件几何钉死，「见过」不产生位移
- **C5 推墙失败**：窗口 / base / 损失 / 初始化 / 采样 / 条件器 / pitch 九个旋钮全部实测排除
- **C33/C37 算符地板**：z_wall = 1.135·S·p_img/λ，无源光路在固定像尺寸下移不动墙
- **C52 交付口径**：照明 σ_λ 未知时唯一稳赢形态是 bank（phased bank vs 精修的最终判决）
- **C59 载波说**：墙 = 几何相变（q* = m·p²）× 高频载波策略——撞墙网络把 98%+ 能量压在载波上，分水岭是会不会随距离切换编码
- **C60 惩罚不提供策略**：频谱正则压载波，剂量越大深区越差——低频策略只能由数据或逐图优化驱动
- **C63 容量破零和**：沟 = 条件器路径容量不足，净增加容量（f90）打破零和，四条周期沟真正消除
- **C65 单权重全带**：f90 一个权重覆盖 q∈[31.5k, 135k] 全段 ≥25、无沟、近至 z=70
- **C66 前馈低频策略墙**：低频前馈编码的近端极限在 q≈30k——换前馈策略把墙推近 40% 但不能消除；逐图优化可把 25 dB 边界再推左到 q≈2.8k–5.3k（6–11×），说明它是前馈策略/预算极限，不是物理地板

## 复算

```bash
# 1. 墙定律 LOO 验证
python wall_law/analyze/qwall_loo_validation.py
# 2. 带宽稳健性判决
python wall_law/analyze/bandwidth_robust_verdict.py
# 3. 11 波长扫描合并
python wall_law/analyze/lambdascan_merge_verdict.py
# 4. README/博客数字与图重注入（家规 4）
python make_readme_fig.py && python make_readme_cards.py && python make_ladder_fig.py && python build_readme.py && python blog/build_wall.py && python blog/build_delivery.py && python blog/build_nearfield.py && python blog/build_index.py && python blog/build_en.py
```

## 仓库结构

```
blog/            系列中文博客（目录 + 篇一 wall + 篇二 delivery + 篇三 nearfield，GitHub Pages 门面）+ assets（8 张程序化 SVG）+ 100 个判决 JSON + 重建脚本
wall_law/        墙定律线：data（142 判决 JSON）/ analyze（4 复算脚本）/ docs（05 实验日志 + 06 结论 + 07 代号表 + 09 结论金字塔 + 10 卡池 + 13 交付）
backprop_field/  反传场线：code（27 训练评测脚本，含 run_f79/f80/f81 预登记卡 + f82/f83/f84 审计卡）+ data（75 JSON）+ experiments
```

## 预登记纪律

每个实验判决之前，判据先写死在 `wall_law/docs/05_experiment_log.md`（先于出数）。
commit 按实验号组织——**git history = 公开实验日志**。判决 JSON 全部可由 analyze/ 脚本复算。

## License

- 代码（.py/.sh）：**MIT**（[LICENSE](LICENSE)）
- 博客文字 / 图表 / 文档：**CC BY 4.0**（[LICENSE-CC](LICENSE-CC)）

## 引用

这个仓库没有论文——但归档快照有 DOI，**引用它和引用数据集/软件一样正式**（Zenodo 与 DataCite 注册，引用管理工具都能识别）。觉得有用，这样引：

**文本引用**：Arcohyp. (2026). *cgh-wall-law: The quality wall of feed-forward neural CGH is a predictable law (q\* = L·p)* (v0.3.2). Zenodo. [10.5281/zenodo.25312808](https://doi.org/10.5281/zenodo.25312808)（concept DOI，恒指最新版）

**BibTeX**（仓库根目录的 [CITATION.cff](CITATION.cff) 会让 GitHub 侧栏直接出现 "Cite this repository" 按钮）：

```bibtex
@misc{arcohyp2026cghwalllaw,
  author    = {Arcohyp},
  title     = {cgh-wall-law: The quality wall of feed-forward neural CGH is a predictable law (q* = L·p)},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v0.3.2},
  doi       = {10.5281/zenodo.25312808},
  url       = {https://doi.org/10.5281/zenodo.25312808}
}
```

- 引用博客文字 / 图表：按 **CC BY 4.0**（署名 Arcohyp + 原链接）
- 引用代码：按 **MIT**
