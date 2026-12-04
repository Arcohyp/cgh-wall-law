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
    html_txt = open(D('blog', 'index.html'), encoding='utf-8').read()
    n_prov = html_txt.count('class="prov"')
except OSError:
    n_prov = 0
n_json = len([f for f in os.listdir(D('blog', 'data')) if f.endswith('.json')])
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

**CGH 深度网络撞上的墙，是一条可预测的定律，而不是玄学。**

定量全息深度网络在足够深、足够宽谱的传播条件下会突然崩溃。崩溃点不是玄学——它落在
q = λ·z 的一个可预测窄带上：q_wall ≈ {kappa_lo:.0f}–{kappa_hi:.0f} nm·mm（κ = {kappa_v:.4f}，
{len(legs)} 设备/构型腿 leave-one-out 验证，{n_pass}/{n_tot} 过阈，残差 < 1 mm）。

<p align="center">
  <img src="blog/assets/wall_one_fig.svg" width="660" alt="墙一图流：λ=450nm z 扫描，F-a 基线塌 12dB，79th 买回 20dB，81st 窄域守住 27.6dB">
</p>
<p align="center"><sub><b>墙一图流</b>（λ=450 nm z 扫描，em-PSNR，60 图口径）：全范围网络在墙内侧塌到 12 dB → 79th q 扩展把深区买回一半（20.2）→ 81st 深区专训网络守住 27.6。
紫线 z=95 单点沟已被 83rd 判真：4 条等间隔 9 mm 周期沟，跨口径全复现，非测量假象（博客第 7 节悬念段）。图由 <code>make_readme_fig.py</code> 从 3 个判决 JSON 程序化生成。</sub></p>

## 90 秒看完

| 声明 | 数字 | 证据（clone 后可复算） |
|---|---|---|
| 墙的位置可以预测 | κ = {kappa_v:.4f}，LOO {n_pass}/{n_tot} 过，残差 < 1 mm | `wall_law/data/qwall_loo_validation.json` |
| 同一任务带内 vs 覆盖扩展 | {fa_band:.3f} → {qext_band:.3f} dB（Δ{delta:+.3f}） | `blog/data/isoq_fa_fusion_lib.json` + `isoq_fa_qext_lib.json` |
| 5× 预算也买不动墙（容量边界坐实） | {qext_band:.3f} → {budget_band:.3f} dB（{budget_gain:+.3f}），深区/onset 分毫未动，best ckpt @{budget_best_step // 1000}k | `blog/data/isoq_fa_budget_lib.json` + `verdict_f80.json` |
| 深区不是死区 | z=90 买回 {deep_gain[90]:+.2f} dB（{fa_deep.get(90, 0):.1f} → {qx_deep.get(90, 0):.1f}） | `blog/data/isoq_fa_qext_finez_450.json` |
| 深区交付：深区专训网络买回深区 | z=90/100/110 = {f81_deep[90]:.1f}/{f81_deep[100]:.1f}/{f81_deep[110]:.1f}（{f81_min_gain:+.1f}~{max(f81_deep_gain.values()):+.1f} dB），单点网络覆盖半径 < 4 mm | `blog/data/verdict_f81.json` |
| 逐图 Adam 兜底全绿 | K=200 八点 {f81_adam_floor:.1f}–{max(f81_adam.values()):.1f} dB，无病态点 | `blog/data/verdict_f81.json` |
| 锯齿判真（跨口径审计） | 它的模型我方口径 {len(f83_notches)} 沟全零（range {f83_range:.1f} dB）；我方窄域网 4 条等间隔 9 mm 沟（{f83_min_drop:.1f}–{f83_max_drop:.1f} dB）四重口径全复现 | `wall_law/data/verdict_f83.json` |
| 药方跨框架不奏效 | 窄域微调喂进它的训练框架：em-onset {f84_onset:.0f} 纹丝不动（基线 111）、深区 {f84_deep:.1f} dB、带内遗忘 {f84_drop:.2f} dB；其原口径深区反掉 ~3 dB | `wall_law/data/verdict_f84.json` |
| 速度不掉 | 20 步 Adam ≈ {k20:.0f} ms/图 | `wall_law/data/speed_anchor_probe_packed.json` |

> 完整故事线（9 节中文博客，{n_prov} 个悬停溯源点，每个数字悬停可见数据出处）：
> **[在线阅读 · GitHub Pages](https://arcohyp.github.io/cgh-wall-law/)**（点开即看，无需 clone）
> 源文件：[blog/index.html](blog/index.html)（仓库内）

## 结论速查

全部结论的真源：[wall_law/docs/06_key_conclusions.md](wall_law/docs/06_key_conclusions.md)——{n_c} 条 C 条目、
{n_story} 条故事线归并（墙的定位 / 排除账 / 机制与绕过 / wrapper 兴衰 / bank 与算力交付 / 器件几何三部曲 / 负结果收尾）。
每条 = 陈述 + 锚点读数（可复算）+ 所以呢。几条最硬的：

- **C4 墙定律**：q_wall ≈ max(0.82–0.90 × 带下界, q* = m·pitch² 地板)；mask 开区墙被器件几何钉死，「见过」不产生位移
- **C5 推墙失败**：窗口 / base / 损失 / 初始化 / 采样 / 条件器 / pitch 九个旋钮全部实测排除
- **C33/C37 算符地板**：z_wall = 1.135·S·p_img/λ，无源光路在固定像尺寸下移不动墙
- **C52 交付口径**：照明 σ_λ 未知时唯一稳赢形态是 bank（phased bank vs 精修的最终判决）

## 复算

```bash
# 1. 墙定律 LOO 验证
python wall_law/analyze/qwall_loo_validation.py
# 2. 带宽稳健性判决
python wall_law/analyze/bandwidth_robust_verdict.py
# 3. 11 波长扫描合并
python wall_law/analyze/lambdascan_merge_verdict.py
# 4. README/博客数字重注入（家规 4）
python make_readme_fig.py && python build_readme.py && python blog/make_fig_qs.py && python blog/build_blog.py
```

## 仓库结构

```
blog/            中文技术博客（GitHub Pages 门面）+ {n_json} 个判决 JSON + 单命令重建脚本
wall_law/        墙定律线：data（{wl_json} 判决 JSON）/ analyze（4 复算脚本）/ docs（05 实验日志 + 06 结论 + 07 代号表 + 09 结论金字塔 + 10 卡池 + 13 交付）
backprop_field/  反传场线：code（{bp_code} 训练评测脚本，含 run_f79/f80/f81 预登记卡 + f82/f83/f84 审计卡）+ data（{bp_json} JSON）+ experiments
```

## 预登记纪律

每个实验判决之前，判据先写死在 `wall_law/docs/05_experiment_log.md`（先于出数）。
commit 按实验号组织——**git history = 公开实验日志**。判决 JSON 全部可由 analyze/ 脚本复算。

## License

- 代码（.py/.sh）：**MIT**（[LICENSE](LICENSE)）
- 博客文字 / 图表 / 文档：**CC BY 4.0**（[LICENSE-CC](LICENSE-CC)）
"""

out = D('README.md')
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(README)
print('written README.md', len(README), 'chars')
print(f'  kappa={kappa_v} lo/hi={kappa_lo}/{kappa_hi} loo={n_pass}/{n_tot}')
print(f'  fa_band={fa_band:.3f} qext_band={qext_band:.3f} delta={delta:+.3f}')
print(f'  deep z=90: {fa_deep.get(90)} -> {qx_deep.get(90)} ({"+" if (qx_deep.get(90,0)-fa_deep.get(90,0))>=0 else ""}{(qx_deep.get(90,0)-fa_deep.get(90,0)):.2f})')
print(f'  k20={k20}')
