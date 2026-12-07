#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_readme_fig.py — README 主图「墙一图流」（程序化生成，家规 4：数字 100% 注入）
用法：在 repo 根目录 python make_readme_fig.py
产出：blog/assets/wall_one_fig.svg
数据源（与 README 数字表、博客图 6 严格同源）：
  - blog/data/isoq_fa_fusion_lib.json   C1 组   → F-a 基线（全带通才）
  - blog/data/isoq_fa_qext_finez_450.json members → 79th 覆盖扩展（q 扩展通才）
  - blog/data/isoq_f90_finez_450.json   members → f90 深区网络（条件器扩容版，交付模型）
  - blog/data/isoq_fa_qext_finez_450.json onset_z → 悬崖 onset（程序化读数）
GitHub README 通过 <img src="blog/assets/wall_one_fig.svg"> 引用；SVG 用内联 style，
不依赖外部 CSS（README 环境无样式表，全部自包含）。
"""
import json, os

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

# ---- 数据 ----
fa = load('blog', 'data', 'isoq_fa_fusion_lib.json')
fa_c1 = {m['z']: m['psnr_em_mean'] for g, grp in fa['groups'].items()
         if g.startswith('C1') for m in grp['members']}

qx = load('blog', 'data', 'isoq_fa_qext_finez_450.json')
qx_deep = {m['z']: m['psnr_em_mean'] for m in qx['members'] if m['wl_nm'] == 450}
onset_z = qx['onset_z']            # 111 mm（79th 读数）
onset_th = qx['onset_threshold']   # 25 dB

f90z = load('blog', 'data', 'isoq_f90_finez_450.json')
f90_deep = {m['z']: m['psnr_em_mean'] for m in f90z['members'] if m['wl_nm'] == 450}

# ---- 画布 ----
W, H = 720, 400
ML, MR, MT, MB = 64, 16, 34, 46          # margins
PW, PH = W - ML - MR, H - MT - MB        # plot area
XMIN, XMAX = 80, 205
YMIN, YMAX = 8, 38

def sx(v):  return ML + (v - XMIN) / (XMAX - XMIN) * PW
def sy(v):  return MT + (YMAX - v) / (YMAX - YMIN) * PH

def line(x1, y1, x2, y2, stroke, dash='', w=1.0, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d} opacity="{op}"/>'

def text(x, y, s, size=11, anchor='start', fill='#374151', w='normal', mono=False):
    fam = "font-family='Consolas, monospace'" if mono else "font-family='sans-serif'"
    return f"<text x='{x:.1f}' y='{y:.1f}' {fam} font-size='{size}' text-anchor='{anchor}' fill='{fill}' font-weight='{w}'>{s}</text>"

def polyline(pts, stroke, w=2.4, op=1.0):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" opacity="{op}"/>'

def curve(d, name):
    zs = sorted(d)
    return [(sx(z), sy(d[z])) for z in zs]

# ---- 组装 SVG ----
out = []
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="墙一图流：λ=450nm z 扫描，三条曲线对比">')
out.append(f"<style>text{{font-family:'PingFang SC','Microsoft YaHei',sans-serif}}</style>")
# 底色板：图自带白底+细边框（自包含），GitHub 深色主题下形成卡片、浅色主题下有轮廓，
# 文字颜色无需随主题切换 —— 这是 <img> 引用 SVG 的标准做法（img 内无法响应页面主题）。
out.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#ffffff" stroke="#d8dee9" stroke-width="1"/>')

# 网格与刻度（Y: 10/20/25/30 dB）
for yv in (10, 15, 20, 25, 30, 35):
    out.append(line(ML, sy(yv), W - MR, sy(yv), '#e5e7eb', w=0.8))
    out.append(text(ML - 8, sy(yv) + 4, str(yv), size=10, anchor='end', fill='#6b7280'))
# X: 90/100/110/120/130/150/170/190
for xv in (90, 100, 110, 120, 130, 150, 170, 190):
    out.append(line(sx(xv), MT, sx(xv), H - MB, '#e5e7eb', w=0.8))
    out.append(text(sx(xv), H - MB + 18, str(xv), size=10, anchor='middle', fill='#6b7280'))

# 轴标签
out.append(text(W / 2, H - 6, 'z (mm)', size=11, anchor='middle', fill='#374151'))
out.append(f"<text x='14' y='{(MT + H - MB) / 2 + 4}' transform='rotate(-90 14 {(MT + H - MB) / 2 + 4})' font-size='11' text-anchor='middle' fill='#374151' font-family='sans-serif'>em-PSNR (dB)</text>")

# 25 dB 可用线（绿色虚线）
out.append(line(ML, sy(25), W - MR, sy(25), '#059669', dash='5 4', w=1.2))
out.append(text(ML + 6, sy(25) - 5, f'可用线 {onset_th:.0f} dB', size=10, fill='#059669'))

# 悬崖 onset 竖线（橙色，程序化读数 onset_z=111）
out.append(line(sx(onset_z), MT, sx(onset_z), H - MB, '#ea580c', dash='2 5', w=1.6, op=0.85))
out.append(text(sx(onset_z), MT - 6, f'墙 onset z≈{onset_z:.0f}', size=10, anchor='middle', fill='#ea580c'))

# 三条曲线
# F-a 基线：全 z 范围（C1 组），蓝色
out.append(polyline(curve(fa_c1, 'fa'), '#2563eb', w=2.4))
# 79th q 扩展：深区点（q≥36k，z≤111），橙色，实线圆点
qx_deep_sorted = {z: v for z, v in sorted(qx_deep.items()) if z <= 140}
out.append(polyline([(sx(z), sy(v)) for z, v in qx_deep_sorted.items()], '#ea580c', w=2.4))
# f90 深区网络：z=84–115 全段 1mm 细扫（无沟，绿色）
f90_pts = {z: v for z, v in sorted(f90_deep.items()) if 84 <= z <= 115}
out.append(polyline([(sx(z), sy(v)) for z, v in f90_pts.items()], '#059669', w=2.6))

# 数据点标记（每条曲线每点一个小圆，视觉锚定）
for z, v in sorted(fa_c1.items()):
    out.append(f'<circle cx="{sx(z):.1f}" cy="{sy(v):.1f}" r="2.6" fill="#2563eb"/>')
for z, v in qx_deep_sorted.items():
    out.append(f'<circle cx="{sx(z):.1f}" cy="{sy(v):.1f}" r="2.6" fill="#ea580c"/>')
for z, v in f90_pts.items():
    out.append(f'<circle cx="{sx(z):.1f}" cy="{sy(v):.1f}" r="3.2" fill="#059669"/>')

# 图例（左上空白区：x 70–212，y 46–82，避开 onset 竖线 x≈223 与曲线）
LX, LY = 70, 46
leg = [
    ('#2563eb', 'F-a 基线（全带通才）'),
    ('#ea580c', '79th q 扩展通才'),
    ('#059669', 'f90 深区网络（交付）'),
]
for i, (c, label) in enumerate(leg):
    yy = LY + i * 18
    out.append(line(LX, yy, LX + 20, yy, c, w=2.6))
    out.append(text(LX + 26, yy + 4, label, size=10.5, fill='#374151'))

# 深区读数锚（左下空白带：x 74–204，y 276–300，位于橙色曲线与蓝色基线之间）
fa90 = fa_c1.get(90); qx90 = qx_deep.get(90); f90 = f90_deep.get(90)
if fa90 and qx90 and f90:
    out.append(text(74, 284, 'z=90 三层读数：', size=10, fill='#374151'))
    out.append(text(74, 299, f'{fa90:.1f} → {qx90:.1f} → {f90:.1f} dB', size=10.5, fill='#111827', mono=True))

out.append('</svg>')

svg = '\n'.join(out)
outpath = D('blog', 'assets', 'wall_one_fig.svg')
with open(outpath, 'w', encoding='utf-8', newline='\n') as f:
    f.write(svg)
print('written', outpath, len(svg), 'chars')
print(f'  fa_c1: {len(fa_c1)} pts, qx_deep: {len(qx_deep)} pts (used {len(qx_deep_sorted)}), f90: {len(f90_deep)} pts')
print(f'  onset_z={onset_z}, fa90={fa90:.2f}, qx90={qx90:.2f}, f90_90={f90:.2f}' if fa90 and qx90 and f90 else '  MISSING deep pts')
