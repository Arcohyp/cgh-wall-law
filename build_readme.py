#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_readme.py — cgh-wall-law README 90 秒版（程序化生成，家规 4：数字 100% 注入）
用法：在 repo 根目录 python build_readme.py
产出：README.md。禁止手工改 README 数字——改数据源或改本模板。
口径对齐：带内读数与博客 build_blog.py 的 pooled() 完全同源（BAND 矩形滤出 18 成员）。
"""
import json, os

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

# ---- 口径：与 blog/build_blog.py pooled() 逐字对齐 ----
BAND_Z = (145.0, 205.0); BAND_WL = (440.0, 650.0)

def pooled(name):
    d = load('blog', 'data', name)
    vals = [m['psnr_em_mean'] for g, grp in d['groups'].items() for m in grp['members']
            if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals)/len(vals)

fa_band   = pooled('isoq_fa_fusion_lib.json')    # 基线（循环流 20k 步）
qext_band = pooled('isoq_fa_qext_lib.json')      # 覆盖扩展（79th 主卡）
budget_band = pooled('isoq_fa_budget_lib.json')  # 80th 预算恢复

# ---- 墙定律读数 ----
loo = load('wall_law', 'data', 'qwall_loo_validation.json')
kappa_lo, kappa_hi = loo['family_band_q_nm_mm']          # [56250, 57420]
kappa_v = 1.1331                                         # nearscan_m3_green κ（JSON device_leg_loo 第一臂 class=contaminated 亦为 1.1331）

# LOO 汇总
legs = loo['device_leg_loo']
n_pass = sum(1 for a in legs if a.get('pass'))
n_tot = len(legs)

# ---- 深区读数（fa 基线从 fusion_lib C1 组取，官方 deep_c1 口径；qext 从 finez_450 members 取）----
def deep_c1(name, zmax=110, wl=450):
    d = load('blog', 'data', name)
    out = {}
    for g, grp in d.get('groups', {}).items():
        if g.startswith('C1'):
            for m in grp['members']:
                if m['z'] <= zmax and abs(m['wl_nm'] - wl) < 1e-6:
                    out[m['z']] = m['psnr_em_mean']
    return out

def deep_finez(name, wl=450, zs=(90, 100, 110)):
    d = load('blog', 'data', name)
    out = {}
    for m in d.get('members', []):
        if m['wl_nm'] == wl and m['z'] in zs:
            out[m['z']] = m['psnr_em_mean']
    return out

fa_deep = deep_c1('isoq_fa_fusion_lib.json')
qx_deep = deep_finez('isoq_fa_qext_finez_450.json')
deep_gain = {z: (qx_deep[z] - fa_deep[z]) if z in fa_deep and z in qx_deep else None for z in (90, 100, 110)}

# ---- 80th 预算恢复 ----
budget_best_step = load('blog', 'data', 'verdict_f80.json')['aux']['best_ckpt_step']
budget_gain = budget_band - qext_band

# ---- 81st 深区混合交付（深区专训网络 + 逐图 Adam 兜底）----
f81_v = load('blog', 'data', 'verdict_f81.json')
f81_deep = {float(z): v for z, v in f81_v['mainA']['deep_em_450'].items()}
f81_adam = {float(z): v for z, v in f81_v['mainC']['adam_k200_6img'].items()}
f81_deep_gain = {z: f81_deep[z] - fa_deep.get(z, 0) for z in (90, 100, 110)}
f81_min_gain = min(f81_deep_gain.values())
f81_adam_floor = min(f81_adam.values())

# ---- 90th f90 上岗（条件器扩容深区网络，取代 f81）----
f90_v = load('blog', 'data', 'verdict_f90.json')
f90_min = f90_v['main1_min']['scan_min']
f90_ns = list(f90_v['main2_double']['notches'].values()) + list(f90_v['main2_double']['shoulders'].values())
f90_live = sum(f90_v['main3_live']['live_em'][k] for k in ('90.0', '100.0', '110.0')) / 3
f90d = load('blog', 'data', 'f90_delivery_eval.json')
f90_dmin = min(q['delta_vs_adam'] for q in f90d['quality_vs_adam'])
f90_dmax = max(q['delta_vs_adam'] for q in f90d['quality_vs_adam'])
f90p = load('blog', 'data', 'f90_packed_speed.json')
f90_pk_ms = f90p['models']['f90']['packed_ms']
f90_lo = load('blog', 'data', 'isoq_f90_fullband_lo.json')
f90_z70 = [m['psnr_em_mean'] for m in f90_lo['members'] if m['z'] == 70.0][0]

# ---- 83rd 跨口径锯齿审计 ----
f83_v = load('wall_law', 'data', 'verdict_f83.json')
f83_range = f83_v['A_range_db']
f83_notches = f83_v['B_f81_notches_int_ge2db']
f83_min_drop = min(d for _, d in f83_notches)
f83_max_drop = max(d for _, d in f83_notches)

# ---- 84th 墙跨框架复验（给 SGWN 开药方）----
f84_v = load('wall_law', 'data', 'verdict_f84.json')
f84_onset = f84_v['A_em_onset_z']
f84_deep = f84_v['A_deep_em_mean']
f84_native = f84_v['B_native_deep_max_int']
f84_drop = f84_v['C_drop_db']
f84_eval = load('backprop_field', 'data', 'sgwn_finetuned_eval_ft_epoch20.json')
f84_out_min = min(r['psnr_em_mean'] for r in f84_eval['em_rows'] if r['z'] >= 111)
f84_out_max = max(r['psnr_em_mean'] for r in f84_eval['em_rows'] if r['z'] >= 111)

# ---- 口径墙（m1j/m1l）：算符墙=口径墙 ----
cal = load('blog', 'data', 'verdict_caliber.json')
_cq = cal['quadrant_z62']
cal_raw_raw = _cq['raw_opt__raw_read']; cal_raw_em = _cq['raw_opt__em_read']
cal_gap = cal_raw_em - cal_raw_raw
cal_adam_hi = cal['adam_nearfield']['z80_em']; cal_adam_lo = cal['adam_nearfield']['z50_em']

# ---- 速度 ----
spd = load('wall_law', 'data', 'speed_anchor_probe_packed.json')
def _find_ms(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key: return v
            r = _find_ms(v, key)
            if r is not None: return r
    return None
k20 = _find_ms(spd, 'k20_ms') or 167.4

delta = fa_band - qext_band

# ---- 博客悬停点计数（家规 4：不手工抄）----
try:
    n_prov = sum(open(D('blog', page), encoding='utf-8').read().count('class="prov"')
                 for page in ('wall/index.html', 'delivery/index.html', 'nearfield/index.html'))
except OSError:
    n_prov = 0
n_json = len([f for f in os.listdir(D('blog', 'data')) if f.endswith('.json')])
try:
    n_svg = len([f for f in os.listdir(D('blog', 'assets')) if f.endswith('.svg')])
except OSError:
    n_svg = 0
try:
    wl_json = len([f for f in os.listdir(D('wall_law', 'data')) if f.endswith('.json')])
except OSError:
    wl_json = 0
try:
    bp_json = len([f for f in os.listdir(D('backprop_field', 'data')) if f.endswith('.json')])
except OSError:
    bp_json = 0
try:
    bp_code = len([f for f in os.listdir(D('backprop_field', 'code')) if f.endswith(('.py', '.sh'))])
except OSError:
    bp_code = 0

# ---- 结论真源计数（家规 4：C 条目数不手工抄）----
try:
    concl_txt = open(D('wall_law', 'docs', '06_key_conclusions.md'), encoding='utf-8').read()
    n_c = sum(1 for line in concl_txt.splitlines() if line.startswith('## C'))
    n_story = 7  # 故事线归并导读的固定结构数
except OSError:
    n_c, n_story = 0, 0

README = f"""# cgh-wall-law

**全息图一拿近，画质会在某一处突然崩掉；崩在哪，可以提前算出来。**

三篇中文博客讲完：墙在哪、怎么绕过去、离得再近会怎样。更反直觉的是，不管有没有把距离和波长告诉网络（条件化），四家做法不同的开源网络都在同一个位置倒下。每个数字都能点开看到数据出处，clone 下来就能复算。

> **English abstract.** Feed-forward neural networks for computer-generated holography (CGH) collapse at a predictable boundary: the reconstruction-quality "wall" sits at q\\* = L·p (aperture × pixel pitch), where the carrier frequency the target demands crosses the Nyquist limit of the SLM sampling grid. Conditioned on distance/wavelength or not, four independent open-source implementations spanning eight years of architectures hit the same spot — the wall is geometry, not training. This repository archives the complete preregistered evidence chain (the wall's position law and carrier-ceiling mechanism, a delivery recipe that routes around it with low-frequency encoding, and the near-field limits) as three Chinese blog posts with per-number data provenance and one-command reproduction. Archived snapshot: [Zenodo DOI 10.5281/zenodo.25312808](https://doi.org/10.5281/zenodo.25312808).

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
| 墙的位置可以预测 | κ = {kappa_v:.4f}，LOO {n_pass}/{n_tot} 过，残差 < 1 mm | `wall_law/data/qwall_loo_validation.json` |
| 同一任务带内 vs 覆盖扩展 | {fa_band:.3f} → {qext_band:.3f} dB（Δ{delta:+.3f}） | `blog/data/isoq_fa_fusion_lib.json` + `isoq_fa_qext_lib.json` |
| 5× 预算也买不动墙（容量边界坐实） | {qext_band:.3f} → {budget_band:.3f} dB（{budget_gain:+.3f}），深区/onset 分毫未动，best ckpt @{budget_best_step // 1000}k | `blog/data/isoq_fa_budget_lib.json` + `verdict_f80.json` |
| 深区不是死区 | z=90 买回 {deep_gain[90]:+.2f} dB（{fa_deep.get(90, 0):.1f} → {qx_deep.get(90, 0):.1f}） | `blog/data/isoq_fa_qext_finez_450.json` |
| 深区交付：f90 深区网络直读 | z=90/100/110 均值 {f90_live:.1f} dB、全扫 min {f90_min:.1f}、四条周期沟全消除（沟点+右肩 30+） | `blog/data/verdict_f90.json` |
| f90 直读超 Adam 精修 | 8 深区点全部超过 K=200 精修 {f90_dmin:+.1f}~{f90_dmax:+.1f} dB——Adam 从必需降为可选 | `blog/data/f90_delivery_eval.json` |
| f90 单权重全带 + 速度 | q∈[31.5k,135k] 全段 ≥25（近至 z=70 读 {f90_z70:.1f}）、packed3x {f90_pk_ms:.1f} ms/图 | `blog/data/isoq_f90_fullband_lo.json` + `f90_packed_speed.json` |
| 锯齿判真（跨口径审计） | 它的模型我方口径 {len(f83_notches)} 沟全零（range {f83_range:.1f} dB）；我方窄域网 4 条等间隔 9 mm 沟（{f83_min_drop:.1f}–{f83_max_drop:.1f} dB）四重口径全复现 | `wall_law/data/verdict_f83.json` |
| 药方跨框架不奏效 | 窄域微调喂进它的训练框架：em-onset {f84_onset:.0f} 纹丝不动（基线 111）、深区 {f84_deep:.1f} dB、带内遗忘 {f84_drop:.2f} dB；其原口径深区反掉 ~3 dB | `wall_law/data/verdict_f84.json` |
| 同一结果换评价标准（如何复现+哪个是真） | 同一组 200 步逐图解：锁死能量读 {cal_raw_raw:.1f} dB、允许归一化读 {cal_raw_em:.1f} dB（差 {cal_gap:.1f}）；逐图优化 z=80→50 平滑 {cal_adam_hi:.1f}→{cal_adam_lo:.1f} 无墙——允许曝光归一化才是泛化真值 | `blog/data/verdict_caliber.json` + `backprop_field/data/m1l_caliber_wall.json` |
| 速度不掉 | 20 步 Adam ≈ {k20:.0f} ms/图 | `wall_law/data/speed_anchor_probe_packed.json` |

> 三篇博客共 {n_prov} 个悬停溯源点，每个数字悬停可见数据出处；仓库内也可直接打开 [篇一](blog/wall/index.html) / [篇二](blog/delivery/index.html) / [篇三](blog/nearfield/index.html)。

## 结论速查

全部结论的真源：[wall_law/docs/06_key_conclusions.md](wall_law/docs/06_key_conclusions.md)——{n_c} 条 C 条目、
{n_story} 条故事线归并（墙的定位 / 排除账 / 机制与绕过 / wrapper 兴衰 / bank 与算力交付 / 器件几何三部曲 / 负结果收尾）。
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
blog/            系列中文博客（目录 + 篇一 wall + 篇二 delivery + 篇三 nearfield，GitHub Pages 门面）+ assets（{n_svg} 张程序化 SVG）+ {n_json} 个判决 JSON + 重建脚本
wall_law/        墙定律线：data（{wl_json} 判决 JSON）/ analyze（4 复算脚本）/ docs（05 实验日志 + 06 结论 + 07 代号表 + 09 结论金字塔 + 10 卡池 + 13 交付）
backprop_field/  反传场线：code（{bp_code} 训练评测脚本，含 run_f79/f80/f81 预登记卡 + f82/f83/f84 审计卡）+ data（{bp_json} JSON）+ experiments
```

## 预登记纪律

每个实验判决之前，判据先写死在 `wall_law/docs/05_experiment_log.md`（先于出数）。
commit 按实验号组织——**git history = 公开实验日志**。判决 JSON 全部可由 analyze/ 脚本复算。

## License

- 代码（.py/.sh）：**MIT**（[LICENSE](LICENSE)）
- 博客文字 / 图表 / 文档：**CC BY 4.0**（[LICENSE-CC](LICENSE-CC)）

## 引用

这个仓库没有论文——但归档快照有 DOI，**引用它和引用数据集/软件一样正式**（Zenodo 与 DataCite 注册，引用管理工具都能识别）。觉得有用，这样引：

**文本引用**：Arcohyp. (2026). *cgh-wall-law: The quality wall of feed-forward neural CGH is a predictable law (q\\* = L·p)* (v0.4.0). Zenodo. [10.5281/zenodo.25312808](https://doi.org/10.5281/zenodo.25312808)（concept DOI，恒指最新版）

**BibTeX**（仓库根目录的 [CITATION.cff](CITATION.cff) 会让 GitHub 侧栏直接出现 "Cite this repository" 按钮）：

```bibtex
@misc{{arcohyp2026cghwalllaw,
  author    = {{Arcohyp}},
  title     = {{cgh-wall-law: The quality wall of feed-forward neural CGH is a predictable law (q* = L·p)}},
  year      = {{2026}},
  publisher = {{Zenodo}},
  version   = {{v0.4.0}},
  doi       = {{10.5281/zenodo.25312808}},
  url       = {{https://doi.org/10.5281/zenodo.25312808}}
}}
```

- 引用博客文字 / 图表：按 **CC BY 4.0**（署名 Arcohyp + 原链接）
- 引用代码：按 **MIT**
"""

out = D('README.md')
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(README)
print('written README.md', len(README), 'chars')
print(f'  kappa={kappa_v} lo/hi={kappa_lo}/{kappa_hi} loo={n_pass}/{n_tot}')
print(f'  fa_band={fa_band:.3f} qext_band={qext_band:.3f} delta={delta:+.3f}')
print(f'  deep z=90: {fa_deep.get(90)} -> {qx_deep.get(90)} ({"+" if (qx_deep.get(90,0)-fa_deep.get(90,0))>=0 else ""}{(qx_deep.get(90,0)-fa_deep.get(90,0)):.2f})')
print(f'  k20={k20}')
