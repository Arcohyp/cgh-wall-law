#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_readme_cards.py — README 首屏三篇博客卡片缩略图 + 在线阅读 badge（家规 4：程序化生成）

用法：在 repo 根目录 python make_readme_cards.py
产出（全部自包含 SVG，无外部依赖）：
  blog/assets/card_wall.svg       篇一：四家开源网络，撞同一面墙（verdict_baseline_audit.json）
  blog/assets/card_delivery.svg   篇二：换编码补回崩掉的距离（isoq_f90_* + isoq_fa_fusion_lib.json）
  blog/assets/card_nearfield.svg  篇三：离得再近的四道极限（verdict_nearfield.json + verdict_caliber.json）
  blog/assets/badge_read_online.svg  在线阅读 badge

数据源与 README 数字表、博客、make_readme_fig.py 严格同源；改动请改本脚本，勿手改 SVG。
排版口径（2026-12-17 用户反馈）：字小挤、黑话重 → 字号整体上调、每张卡只留一处标注、
图内不出现 q*/λ/z/cliff/em-PSNR 等术语，轴与图例一律用中文大白话。
"""
import json, os, math

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

W, H = 320, 180
LEFT, RIGHT, TOP, BOT = 34, 304, 38, 144
C_F90, C_FA, C_WALL, C_GRID = '#059669', '#b6bcc4', '#dc2626', '#e5e7eb'

def wrap(title, inner, footer):
    return '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{title}">',
        "<style>text{font-family:'PingFang SC','Microsoft YaHei',sans-serif}</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#ffffff" stroke="#d8dee9" stroke-width="1"/>',
        f'<text x="14" y="25" font-size="13.5" font-weight="650" fill="#111827">{title}</text>',
        inner,
        f'<text x="14" y="171" font-size="11" fill="#6b7280">{footer}</text>',
        '</svg>',
    ])

def text(x, y, s, size=11, anchor='start', fill='#374151', w='normal'):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' fill='{fill}' font-weight='{w}'>{s}</text>"

def line(x1, y1, x2, y2, stroke, dash='', width=1.0, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d} opacity="{op}"/>'

def polyline(pts, stroke, width=1.8, op=1.0):
    p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{width}" opacity="{op}"/>'

def legend(items, y, gap=68):
    """固定间距图例，避免按字长估算导致拥挤。"""
    o = []
    for i, (color, label) in enumerate(items):
        x = LEFT + 2 + i * gap
        o.append(f'<rect x="{x:.1f}" y="{y-4}" width="9" height="4" rx="1" fill="{color}"/>')
        o.append(text(x + 13, y + 1, label, size=10.5))
    return o

def save(name, svg):
    p = D('blog', 'assets', name)
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        f.write(svg)
    print('written', p, len(svg), 'chars')

# ---------------------------------------------------------------- 卡 1：四家同墙
audit = load('blog', 'data', 'verdict_baseline_audit.json')
wall_z = audit['control_sgwn']['onset_z']
q_star = audit['q_star']
series = [('sgwn', '#2563eb', 'SGWN'), ('ccnncgh', '#ea580c', 'CCNN'),
          ('wgcnet', '#7c3aed', 'WGCNet'), ('holonet', '#059669', 'HoloNet')]
z0, z1, y0, y1 = 80.0, 140.0, 8.0, 40.0
sx = lambda z: LEFT + (z - z0) / (z1 - z0) * (RIGHT - LEFT)
sy = lambda v: BOT - (v - y0) / (y1 - y0) * (BOT - TOP)
o = []
for v in (15, 25, 35):
    o.append(line(LEFT, sy(v), RIGHT, sy(v), C_GRID, width=0.8))
    o.append(text(LEFT - 6, sy(v) + 4, str(v), size=10.5, anchor='end', fill='#9ca3af'))
o.append(line(LEFT, sy(25), RIGHT, sy(25), C_F90, dash='4 3', width=1.0, op=0.8))
o.append(line(sx(wall_z), TOP, sx(wall_z), BOT, C_WALL, dash='3 3', width=1.5, op=0.9))
o.append(text(sx(wall_z) + 6, TOP + 13, '墙在这里', size=11, fill=C_WALL, w='650'))
for key, color, _ in series:
    c = audit['baselines'][key]['curve']
    o.append(polyline([(sx(z), sy(v)) for z, v in zip(c['z'], c['em']) if z0 <= z <= z1], color))
o += legend([(c, lab) for _, c, lab in series], BOT + 12, gap=68)
save('card_wall.svg', wrap('四家开源网络，撞同一面墙', '\n'.join(o),
     '做法不同、年代不同，都在同一个位置倒下'))

# ---------------------------------------------------------------- 卡 3：换编码补回崩掉的距离
f90 = {}
for name in ('isoq_f90_fullband_lo.json', 'isoq_f90_finez_450.json', 'isoq_f90_fullband_hi.json'):
    for m in load('blog', 'data', name)['members']:
        if m['wl_nm'] == 450:
            f90[m['z']] = m['psnr_em_mean']
fa = load('blog', 'data', 'isoq_fa_fusion_lib.json')
fa_c1 = {m['z']: m['psnr_em_mean'] for g, grp in fa['groups'].items()
         if g.startswith('C1') for m in grp['members']}
x0, x1 = 5.0, 320.0
sx2 = lambda z: LEFT + (math.log10(z) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) * (RIGHT - LEFT)
sy2 = lambda v: BOT - (v - y0) / (y1 - y0) * (BOT - TOP)
o = []
for v in (15, 25, 35):
    o.append(line(LEFT, sy2(v), RIGHT, sy2(v), C_GRID, width=0.8))
    o.append(text(LEFT - 6, sy2(v) + 4, str(v), size=10.5, anchor='end', fill='#9ca3af'))
o.append(line(LEFT, sy2(25), RIGHT, sy2(25), C_F90, dash='4 3', width=1.0, op=0.8))
o.append(line(sx2(wall_z), TOP, sx2(wall_z), BOT, C_WALL, dash='3 3', width=1.5, op=0.9))
o.append(text(sx2(wall_z) - 6, TOP + 13, '墙', size=11, anchor='end', fill=C_WALL, w='650'))
fa_pts = sorted((z, v) for z, v in fa_c1.items() if z >= 85)
o.append(polyline([(sx2(z), sy2(v)) for z, v in fa_pts], C_FA, width=2.0))
for lo, hi in ((60, 78), (84, 115), (130, 300)):
    o.append(polyline([(sx2(z), sy2(v)) for z, v in sorted(f90.items()) if lo <= z <= hi], C_F90, width=2.6))
o += legend([(C_F90, '新编码'), (C_FA, '原网络')], BOT + 12, gap=90)
o.append(text(RIGHT, TOP + 13, '越往右越远', size=10.5, anchor='end', fill='#9ca3af'))
save('card_delivery.svg', wrap('换种编码，补回那段距离', '\n'.join(o),
     '绿线在原本崩掉的区间稳住；灰线到墙就掉下去'))

# ---------------------------------------------------------------- 卡 4：近场四道极限
nf = load('blog', 'data', 'verdict_nearfield.json')
tw = load('blog', 'data', 'verdict_caliber.json')['three_walls']
nz0, nz1 = 5.0, 80.0
snx = lambda z: LEFT + (z - nz0) / (nz1 - nz0) * (RIGHT - LEFT)
sny = lambda v: BOT - (v - 8.0) / (32.0 - 8.0) * (BOT - TOP)
fzs = nf['f90_nat']['zs']
floor_lo = min(nf['K_scan']['803']['rows'][-1]['z25_mm'], nf['K_scan']['810']['rows'][-1]['z25_mm'])
floor_hi = max(nf['K_scan']['803']['rows'][-1]['z25_mm'], nf['K_scan']['810']['rows'][-1]['z25_mm'])
o = []
o.append(f'<rect x="{snx(floor_lo):.1f}" y="{TOP}" width="{snx(floor_hi)-snx(floor_lo):.1f}" height="{BOT-TOP}" fill="{C_F90}" opacity="0.10"/>')
for v in (15, 25):
    o.append(line(LEFT, sny(v), RIGHT, sny(v), C_GRID, width=0.8))
    o.append(text(LEFT - 6, sny(v) + 4, str(v), size=10.5, anchor='end', fill='#9ca3af'))
o.append(line(LEFT, sny(25), RIGHT, sny(25), C_F90, dash='4 3', width=1.1, op=0.85))
for key, color, label in (('physics_grad_floor_z', '#93c5fd', '40'), ('adam_reach_z', '#60a5fa', '50'),
                          ('mask_knee_z', '#a78bfa', '62'), ('lowfreq_strategy_wall_z', '#ea580c', '68')):
    z = tw[key]
    o.append(line(snx(z), TOP, snx(z), BOT, color, dash='2 3', width=1.3, op=0.9))
    o.append(text(snx(z), TOP + 13, label, size=10.5, anchor='middle', fill=color, w='650'))
for key in ('803', '810'):
    o.append(polyline([(snx(z), sny(v)) for z, v in zip(fzs, nf['f90_nat']['rows'][key])],
                      '#86c8ae', width=2.0, op=0.9))
o.append(text(LEFT, BOT + 12, '更近', size=10.5, fill='#9ca3af'))
o.append(text(RIGHT, BOT + 12, '更远（毫米）', size=10.5, anchor='end', fill='#9ca3af'))
save('card_nearfield.svg', wrap('离得再近，会撞上什么？', '\n'.join(o),
     '绿影 = 单独调每张图能到的最近处；竖线 = 四道极限'))

# ---------------------------------------------------------------- 在线阅读 badge
BW, BH = 268, 34
badge = '\n'.join([
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BW} {BH}" role="img" aria-label="在线阅读三篇博客">',
    "<style>text{font-family:'PingFang SC','Microsoft YaHei',sans-serif}</style>",
    f'<rect x="0" y="0" width="{BW}" height="{BH}" rx="17" fill="#2563eb"/>',
    f'<path d="M 18 12 L 18 22 L 26 17 Z" fill="#ffffff"/>',
    f'<text x="36" y="22" font-size="14" font-weight="650" fill="#ffffff">在线阅读三篇博客 · GitHub Pages</text>',
    '</svg>',
])
save('badge_read_online.svg', badge)
print('  wall_z=%.0f q_star=%.0f f90_pts=%d fa_pts=%d' %
      (wall_z, q_star, len(f90), len(fa_pts)))
