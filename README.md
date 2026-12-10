# cgh-wall-law

**CGH 深度网络撞上的墙，是一条可预测的定律，而不是玄学。**

定量全息深度网络在足够深、足够宽谱的传播条件下会突然崩溃。崩溃点不是玄学——它落在
q = λ·z 的一个可预测窄带上：q_wall ≈ 56250–57420 nm·mm（κ = 1.1331，
31 设备/构型腿 leave-one-out 验证，29/31 过阈，残差 < 1 mm）。

<p align="center">
  <img src="blog/assets/wall_one_fig.svg" width="660" alt="一图看全系列：log z 轴上 f90 单权重全带 30+、通才在载波墙坠崖、近场四道极限">
</p>
<p align="center"><sub><b>一图看全系列</b>（λ=450 nm，log z 轴，em-PSNR）：绿线 = f90 单权重横贯 z=60–300（z≈70 擦过 25 dB 可用线，z≥84 全带 30+）——<b>篇二</b>的交付主角；
灰线 = 全带通才在 z≈111 坠崖（载波墙 q*≈49.8k，<b>篇一</b>）；左侧虚线 = f90 冻结权重在近场（z=5–70 只有 9–15 dB）——
前馈的近场极限在 q≈30k（前馈低频策略墙，z≈68），逐图优化地板在 q≈2.8k–5.3k（绿色阴影，<b>篇三</b>）。图由 <code>make_readme_fig.py</code> 从判决 JSON 程序化生成。</sub></p>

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

> 完整故事线（系列中文博客：篇一《墙篇》+ 篇二《交付篇》+ 篇三《近场篇》，145 个悬停溯源点，每个数字悬停可见数据出处）：
> **[在线阅读 · GitHub Pages](https://arcohyp.github.io/cgh-wall-law/)**（系列目录页，点开即看）
> 篇一《墙篇》[blog/wall/](blog/wall/index.html) · 篇二《交付篇》[blog/delivery/](blog/delivery/index.html) · 篇三《近场篇》[blog/nearfield/](blog/nearfield/index.html)

## 结论速查

全部结论的真源：[wall_law/docs/06_key_conclusions.md](wall_law/docs/06_key_conclusions.md)——56 条 C 条目、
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
# 4. README/博客数字重注入（家规 4）
python make_readme_fig.py && python build_readme.py && python blog/build_wall.py && python blog/build_delivery.py && python blog/build_nearfield.py && python blog/build_index.py
```

## 仓库结构

```
blog/            系列中文博客（目录 + 篇一 wall + 篇二 delivery + 篇三 nearfield，GitHub Pages 门面）+ 78 个判决 JSON + 重建脚本
wall_law/        墙定律线：data（142 判决 JSON）/ analyze（4 复算脚本）/ docs（05 实验日志 + 06 结论 + 07 代号表 + 09 结论金字塔 + 10 卡池 + 13 交付）
backprop_field/  反传场线：code（26 训练评测脚本，含 run_f79/f80/f81 预登记卡 + f82/f83/f84 审计卡）+ data（69 JSON）+ experiments
```

## 预登记纪律

每个实验判决之前，判据先写死在 `wall_law/docs/05_experiment_log.md`（先于出数）。
commit 按实验号组织——**git history = 公开实验日志**。判决 JSON 全部可由 analyze/ 脚本复算。

## License

- 代码（.py/.sh）：**MIT**（[LICENSE](LICENSE)）
- 博客文字 / 图表 / 文档：**CC BY 4.0**（[LICENSE-CC](LICENSE-CC)）
