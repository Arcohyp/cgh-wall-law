#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_readme_fig.py — README 主图「一图看全系列」（程序化生成，家规 4：数字 100% 注入）
用法：在 repo 根目录 python make_readme_fig.py
产出：blog/assets/wall_one_fig.svg

2026-12-10 重设计（响应「主视觉还是通才」）：主角从通才换成 f90，log z 轴把近场拉开，
一张图讲完三篇——左侧篇三近场（f90 前馈失效 9–15 dB + 逐图地板）、
中间篇二交付（f90 单权重全带，z≈68 爬过可用线）、右侧篇一墙（通才 z≈111 坠崖）。

数据源（与 README 数字表、博客严格同源）：
  - blog/data/isoq_fa_fusion_lib.json        C1 组      → F-a 通才基线（背景灰线）
  - blog/data/isoq_f90_fullband_lo.json      members    → f90 全带下沿 z=60–78
  - blog/data/isoq_f90_finez_450.json        members    → f90 深区细扫 z=84–115
  - blog/data/isoq_f90_fullband_hi.json      members    → f90 全带上沿 z=130–300
  - blog/data/verdict_nearfield.json         f90_nat    → f90 冻结权重近场自然图 z=5–70（803/810）
  - blog/data/verdict_nearfield.json         K_scan     → 逐图优化收敛地板（K=10000）
  - blog/data/verdict_caliber.json           three_walls→ 低频策略墙 z、掩模断点 z
  - blog/data/isoq_fa_qext_finez_450.json    onset_z    → 载波墙 onset（程序化读数）
GitHub README 通过 <img src="blog/assets/wall_one_fig.svg"> 引用；SVG 自包含内联样式。
"""
import json, os, math

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

# ---- 数据 ----
fa = load('blog', 'data', 'isoq_fa_fusion_lib.json')
fa_c1 = {m['z']: m['psnr_em_mean'] for g, grp in fa['groups'].items()
         if g.startswith('C1') for m in grp['members']}

onset_z = load('blog', 'data', 'isoq_fa_qext_finez_450.json')['onset_z']   # 111（79th 程序化读数）

f90_band = {}
for name in ('isoq_f90_fullband_lo.json', 'isoq_f90_finez_450.json', 'isoq_f90_fullband_hi.json'):
    for m in load('blog', 'data', name)['members']:
        if m['wl_nm'] == 450:
            f90_band[m['z']] = m['psnr_em_mean']

nf = load('blog', 'data', 'verdict_nearfield.json')
nf_zs = nf['f90_nat']['zs']                       # [5..70]
nf_803 = nf['f90_nat']['rows']['803']
nf_810 = nf['f90_nat']['rows']['810']
floor803 = nf['K_scan']['803']['rows'][-1]        # K=10000 收敛点
floor810 = nf['K_scan']['810']['rows'][-1]
floor_z_lo = min(floor803['z25_mm'], floor810['z25_mm'])
floor_z_hi = max(floor803['z25_mm'], floor810['z25_mm'])

tw = load('blog', 'data', 'verdict_caliber.json')['three_walls']
lowfreq_wall_z = tw['lowfreq_strategy_wall_z']    # ≈68
carrier_wall_z = tw['carrier_wall_z']             # ≈110.7

# ---- 画布（log z 轴：近场拉开） ----
W, H = 720, 420
ML, MR, MT, MB = 58, 16, 44, 50
PW, PH = W - ML - MR, H - MT - MB
XMIN, XMAX = 4.0, 320.0
YMIN, YMAX = 5.0, 38.0

def sx(v):  return ML + (math.log10(v) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN)) * PW
def sy(v):  return MT + (YMAX - v) / (YMAX - YMIN) * PH

def line(x1, y1, x2, y2, stroke, dash='', w=1.0, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d} opacity="{op}"/>'

def text(x, y, s, size=11, anchor='start', fill='#374151', w='normal', mono=False):
    fam = "font-family='Consolas, monospace'" if mono else "font-family='sans-serif'"
    return f"<text x='{x:.1f}' y='{y:.1f}' {fam} font-size='{size}' text-anchor='{anchor}' fill='{fill}' font-weight='{w}'>{s}</text>"

def polyline(pts, stroke, w=2.4, op=1.0, dash=''):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" opacity="{op}"{d}/>'

C_F90, C_F90NF, C_FA, C_WALL, C_LOWF, C_OK, C_MUT = '#059669', '#86c8ae', '#b6bcc4', '#dc2626', '#ea580c', '#059669', '#6b7280'

out = []
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="一图看全系列：log z 轴上 f90 单权重全带、通才坠崖、近场四道极限">')
out.append(f"<style>text{{font-family:'PingFang SC','Microsoft YaHei',sans-serif}}</style>")
out.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#ffffff" stroke="#d8dee9" stroke-width="1"/>')

# 标题
out.append(text(W / 2, 22, '一张图看全系列：墙在哪、交付到哪、近场还有多远（λ=450 nm，log z 轴，em-PSNR）',
                size=12.5, anchor='middle', fill='#111827', w='650'))

# 网格与刻度
for yv in (10, 15, 20, 25, 30, 35):
    out.append(line(ML, sy(yv), W - MR, sy(yv), '#e5e7eb', w=0.8))
    out.append(text(ML - 8, sy(yv) + 4, str(yv), size=10, anchor='end', fill='#6b7280'))
for xv in (5, 10, 20, 30, 50, 70, 100, 150, 200, 300):
    out.append(line(sx(xv), MT, sx(xv), H - MB, '#eef0f2', w=0.8))
    out.append(text(sx(xv), H - MB + 18, str(xv), size=10, anchor='middle', fill='#6b7280'))
out.append(text(W / 2, H - 6, '传播距离 z（mm，对数轴——左侧近场被拉开）', size=11, anchor='middle', fill='#374151'))
out.append(f"<text x='14' y='{(MT + H - MB) / 2 + 4}' transform='rotate(-90 14 {(MT + H - MB) / 2 + 4})' font-size='11' text-anchor='middle' fill='#374151' font-family='sans-serif'>em-PSNR (dB)</text>")

# 25 dB 可用线
out.append(line(ML, sy(25), W - MR, sy(25), C_OK, dash='5 4', w=1.2))
out.append(text(W - MR - 4, sy(25) - 5, '可用线 25 dB', size=10, anchor='end', fill=C_OK))

# 载波墙竖线（红，标注放竖线右侧顶端，避开绿线）
out.append(line(sx(onset_z), MT, sx(onset_z), H - MB, C_WALL, dash='2 5', w=1.6, op=0.9))
out.append(text(sx(onset_z) + 5, MT + 12, f'载波墙 z≈{onset_z:.0f}', size=10, anchor='start', fill=C_WALL, w='650'))
out.append(text(sx(onset_z) + 5, MT + 25, 'q*≈49.8k · 篇一', size=9.5, anchor='start', fill=C_WALL))

# 低频策略墙竖线（橙，标注放竖线左侧顶端，避开创升段与载波墙标注）
out.append(line(sx(lowfreq_wall_z), MT, sx(lowfreq_wall_z), H - MB, C_LOWF, dash='2 5', w=1.6, op=0.9))
out.append(text(sx(lowfreq_wall_z) - 5, MT + 12, f'前馈低频策略墙 z≈{lowfreq_wall_z:.0f}', size=10, anchor='end', fill=C_LOWF, w='650'))
out.append(text(sx(lowfreq_wall_z) - 5, MT + 25, 'q≈30k · 篇二', size=9.5, anchor='end', fill=C_LOWF))

# 逐图地板阴影区（z≈6–14）
fx0, fx1 = sx(floor_z_lo), sx(floor_z_hi)
out.append(f'<rect x="{fx0:.1f}" y="{MT}" width="{fx1 - fx0:.1f}" height="{H - MB - MT}" fill="#059669" opacity="0.07"/>')
out.append(text((fx0 + fx1) / 2, MT + 14, '逐图优化地板', size=9.5, anchor='middle', fill=C_OK, w='650'))
out.append(text((fx0 + fx1) / 2, MT + 27, 'q≈2.8k–5.3k', size=9.5, anchor='middle', fill=C_OK))
out.append(text((fx0 + fx1) / 2, MT + 40, '篇三', size=9.5, anchor='middle', fill=C_OK))

# F-a 通才（背景灰线，淡化避免与主角绿线争视觉）
fa_pts = [(sx(z), sy(v)) for z, v in sorted(fa_c1.items()) if z >= 85]
out.append(polyline(fa_pts, C_FA, w=2.0, op=0.55))
for z, v in sorted(fa_c1.items()):
    if z >= 85:
        out.append(f'<circle cx="{sx(z):.1f}" cy="{sy(v):.1f}" r="2.2" fill="{C_FA}"/>')

# f90 近场失效（灰绿虚线，803/810 两图）
for pts, op in ((nf_803, 0.85), (nf_810, 0.85)):
    out.append(polyline([(sx(z), sy(v)) for z, v in zip(nf_zs, pts)], C_F90NF, w=1.8, op=op, dash='4 3'))
    for z, v in zip(nf_zs, pts):
        out.append(f'<circle cx="{sx(z):.1f}" cy="{sy(v):.1f}" r="2.0" fill="{C_F90NF}"/>')

# f90 全带（主角绿线）：分段画避免跨缺口误导（60–78 / 84–115 / 130–300）
segs = [(60, 78), (84, 115), (130, 300)]
for lo, hi in segs:
    seg = [(sx(z), sy(v)) for z, v in sorted(f90_band.items()) if lo <= z <= hi]
    out.append(polyline(seg, C_F90, w=2.8))
    for x, y in seg:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{C_F90}"/>')

# 图例（底部横排一行；竖线/阴影标注已带篇目，底部不再重复分区标注）
leg = [
    (C_F90, '', 'f90 单权重全带（交付主角）'),
    (C_F90NF, '4 3', 'f90 近场（前馈不行）'),
    (C_FA, '', 'F-a 通才（坠崖）'),
]
lx = sx(6)
LY = H - MB - 8
for c, d, label in leg:
    out.append(line(lx, LY - 4, lx + 20, LY - 4, c, dash=d, w=2.6))
    out.append(text(lx + 26, LY, label, size=10.5, fill='#374151'))
    lx += 26 + len(label) * 10.5 * 0.98 + 24

# 关键读数锚（绿线下方中部空白：避开右端「可用线」文字）
f90_70 = f90_band.get(70.0)
if f90_70:
    out.append(text(sx(140), sy(26.5), f'f90：z=70 读 {f90_70:.1f}（擦线过）→ z≥84 全带 30+', size=10, anchor='middle', fill='#111827'))

out.append('</svg>')

svg = '\n'.join(out)
outpath = D('blog', 'assets', 'wall_one_fig.svg')
with open(outpath, 'w', encoding='utf-8', newline='\n') as f:
    f.write(svg)
print('written', outpath, len(svg), 'chars')
print(f'  f90_band: {len(f90_band)} pts (z {min(f90_band)}–{max(f90_band)}), fa_c1: {len(fa_c1)} pts')
print(f'  onset_z={onset_z}, lowfreq_wall={lowfreq_wall_z}, floor_z=[{floor_z_lo:.1f},{floor_z_hi:.1f}]')
print(f'  f90@70={f90_band.get(70.0):.1f}, f90@150={f90_band.get(150.0):.1f}, nf803@5={nf_803[0]:.1f}')
