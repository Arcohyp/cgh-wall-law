#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_ladder_fig.py — 系列地图「四级墙天梯图」中英双语版（程序化生成，家规 4：数字可溯源）
用法：在 repo 根目录 python make_ladder_fig.py
产出：blog/assets/ladder_fig.svg（中文）+ blog/assets/ladder_fig_en.svg（English）

四族近场极限（λ=450 nm 同几何口径）：
  载波族  q* = 49.8k（z≈110.6，悬崖）   ← verdict_caliber.json:three_walls.carrier_wall_z
  算子族  q  = 38.25k（z=85，糊状窗口）  ← wall_law/docs/06 · C9（上游 m2_sfo dense 扫描归档读数）
  低频族  q ≈ 30k（z≈67，硬边界）       ← verdict_caliber.json:three_walls.lowfreq_strategy_wall_z
  逐图族  地板 q≈2.8–5.3k（z≈6–12）    ← verdict_nearfield.json:K_scan.*.rows[-1].z25_mm
          整形档 z≈7–21                 ← verdict_shaping.json:criteria.P4.common_delivery.*.z25
2026-12-23 v3：双语双文件；GAP 26 / MT 72 / 画布加高，修顶部与行间标签拥挤。
"""
import json, os

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

# ---- 数据（可溯源） ----
tw = load('blog', 'data', 'verdict_caliber.json')['three_walls']
z_carrier = tw['carrier_wall_z']
z_lowfreq = tw['lowfreq_strategy_wall_z']

nf = load('blog', 'data', 'verdict_nearfield.json')
floor_lo = min(nf['K_scan'][k]['rows'][-1]['z25_mm'] for k in ('803', '810'))
floor_hi = max(nf['K_scan'][k]['rows'][-1]['z25_mm'] for k in ('803', '810'))

shp = load('blog', 'data', 'verdict_shaping.json')['criteria']['P4']['common_delivery']
shp_zs = sorted(v['z25'] * 1000.0 / 450.0 for v in shp.values())
shp_lo, shp_hi = shp_zs[0], shp_zs[-1]

Z_SFO_WALL, Z_SFO_WIN_HI, Z_SFO_WRAP_HI = 85.0, 114.0, 150.0
Q = lambda z: z * 0.45

C_CARRIER, C_SFO, C_LOW, C_PER = '#dc2626', '#ea580c', '#0f766e', '#059669'
C_DEAD, C_DEAD_LN, C_TXT, C_MUT = '#f3f4f6', '#e5e7eb', '#1f2937', '#6b7280'

TEXT = {
    'zh': {
        'title': '四级墙：每族有自己的需求曲线，于是有自己的墙',
        'sub': '前馈网络按编码策略分族（λ = 450 nm，同一 4K/3.6 µm 几何）',
        'rows': [('载波族', '五家开源（含 F-a）', '篇一'), ('算子族', 'SFO（档案 C9/C18）', '档案'),
                 ('低频族', 'f90 · 单权重', '篇二'), ('逐图优化', '+ 谱整形（篇三）', '篇三')],
        'dead': '死区（拿近即崩）',
        'w_carrier': '载波墙 q* = 49.8k · z = %.1f · 悬崖',
        'w_sfo': '窗口 q = 38.25k · z = 85–114 · 糊状',
        'w_low': '低频策略墙 q ≈ 30k · z ≈ %.0f · 硬边界',
        'w_floor': '逐图地板 q ≈ 2.8–5.3k · z ≈ %.0f–%.0f',
        'shaping': '整形档 → %.0f',
        'wrap': 'wrapper →150',
        'note': ['每行右侧浅色为该族「活着」的区间；竖线（实=硬边界、虚=糊状）为该族的近场极限：墙 / 窗沿 / 地板。'],
        'chip_w': 52,
    },
    'en': {
        'title': 'Four walls: each family has its own demand curve, and its own wall',
        'sub': 'Feed-forward networks grouped by encoding strategy (λ = 450 nm, same 4K/3.6 µm geometry)',
        'rows': [('Carrier', 'five open-source nets (incl. F-a)', 'Part 1'), ('Operator', 'SFO (archive C9/C18)', 'Archive'),
                 ('Low-freq', 'f90 · single weight', 'Part 2'), ('Per-image', '+ spectral shaping (Part 3)', 'Part 3')],
        'dead': 'dead zone (collapse)',
        'w_carrier': 'carrier wall q* = 49.8k · z = %.1f · cliff',
        'w_sfo': 'window q = 38.25k · z = 85–114 · soft',
        'w_low': 'low-freq wall q ≈ 30k · z ≈ %.0f · hard edge',
        'w_floor': 'per-image floor q ≈ 2.8–5.3k · z ≈ %.0f–%.0f',
        'shaping': 'shaping → %.0f',
        'wrap': 'wrapper →150',
        'note': ['Light area to the right of each row = where the family works;',
                 'ticks (solid = hard edge, dashed = soft) mark its near-field limit: wall / window edge / floor.'],
        'chip_w': 62,
    },
}

W = 720
ML, MR, MT, MB = 160, 116, 72, 52
PW = W - ML - MR
ZMIN, ZMAX = 0.0, 150.0
SX = lambda z: ML + (z - ZMIN) / (ZMAX - ZMIN) * PW
ROW_H, GAP, Y0 = 46, 26, 100

def txt(x, y, s, size=11.5, fill=C_TXT, anchor='middle', w='400', opacity=1.0):
    return ('<text x="%.1f" y="%.1f" font-size="%s" fill="%s" text-anchor="%s" '
            'font-weight="%s" opacity="%.2f">%s</text>' % (x, y, size, fill, anchor, w, opacity, s))

def rect(x, y, w, h, fill, opacity=1.0, rx=0, stroke='none', dash=None):
    d = ' stroke-dasharray="%s"' % dash if dash else ''
    st = ' stroke="%s" stroke-width="1"' % stroke if stroke != 'none' else ''
    return '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%d" fill="%s" opacity="%.2f"%s%s/>' % (
        x, y, w, h, rx, fill, opacity, st, d)

def wall_tick(z, y, color, dashed=False):
    dash = ' stroke-dasharray="4 3"' if dashed else ''
    return ('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2"%s/>'
            % (SX(z), y - 5, SX(z), y + ROW_H + 5, color, dash))

def build(lang):
    T = TEXT[lang]
    H = Y0 + 4 * (ROW_H + GAP) + 8 + 38 + 16 * (len(T['note']) - 1) + 10
    svg = []
    svg.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
               'font-family="system-ui,-apple-system,\'Segoe UI\',sans-serif">' % (W, H))
    svg.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
               'orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5"/></marker></defs>')
    svg.append(txt(W / 2, 26, T['title'], 14, C_TXT, w='600'))
    svg.append(txt(W / 2, 46, T['sub'], 11.5, C_MUT))

    for z in range(0, 151, 25):
        x = SX(z)
        svg.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (x, MT - 8, x, MT - 3, C_DEAD_LN))
        svg.append(txt(x, MT - 14, '%.1fk' % Q(z), 10, C_MUT))
    svg.append(txt(SX(ZMAX) + 14, MT - 14, 'q=λz', 10, C_MUT, anchor='start'))

    for i, (name, sub, chip) in enumerate(T['rows']):
        color = (C_CARRIER, C_SFO, C_LOW, C_PER)[i]
        y = Y0 + i * (ROW_H + GAP)
        svg.append(txt(ML - 12, y + ROW_H / 2 - 4, name, 13, C_TXT, anchor='end', w='600'))
        svg.append(txt(ML - 12, y + ROW_H / 2 + 13, sub, 9.5, C_MUT, anchor='end'))
        svg.append(rect(SX(ZMIN), y, PW, ROW_H, C_DEAD, rx=6))
        if i == 0:
            svg.append(txt(SX(z_carrier / 2), y + ROW_H / 2 + 4, T['dead'], 10, C_MUT, opacity=0.8))
            svg.append(rect(SX(z_carrier), y, SX(ZMAX) - SX(z_carrier), ROW_H, color, opacity=0.16, rx=6))
            svg.append(wall_tick(z_carrier, y, color))
            svg.append(txt(SX(z_carrier) - 6, y - 12, T['w_carrier'] % z_carrier, 10.5, color, anchor='end', w='600'))
        elif i == 1:
            svg.append(rect(SX(Z_SFO_WALL), y, SX(Z_SFO_WIN_HI) - SX(Z_SFO_WALL), ROW_H, color, opacity=0.18, rx=6))
            svg.append(wall_tick(Z_SFO_WALL, y, color, dashed=True))
            svg.append(wall_tick(Z_SFO_WIN_HI, y, color, dashed=True))
            svg.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.2" stroke-dasharray="2 2" marker-end="url(#arr)"/>'
                       % (SX(Z_SFO_WIN_HI), y + ROW_H / 2, SX(Z_SFO_WRAP_HI), y + ROW_H / 2, color))
            svg.append(txt((SX(Z_SFO_WALL) + SX(Z_SFO_WIN_HI)) / 2, y - 12, T['w_sfo'], 10.5, color, w='600'))
            svg.append(txt((SX(Z_SFO_WIN_HI) + SX(Z_SFO_WRAP_HI)) / 2, y + ROW_H / 2 - 7, T['wrap'], 9, color))
        elif i == 2:
            svg.append(rect(SX(z_lowfreq), y, SX(ZMAX) - SX(z_lowfreq), ROW_H, color, opacity=0.16, rx=6))
            svg.append(wall_tick(z_lowfreq, y, color))
            svg.append(txt(SX(z_lowfreq) - 6, y - 12, T['w_low'] % z_lowfreq, 10.5, color, anchor='end', w='600'))
        else:
            svg.append(rect(SX(floor_lo), y, SX(ZMAX) - SX(floor_lo), ROW_H, color, opacity=0.14, rx=6))
            svg.append(rect(SX(floor_lo), y, SX(floor_hi) - SX(floor_lo), ROW_H, color, opacity=0.45, rx=4, dash='2 2', stroke=color))
            svg.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5" marker-end="url(#arr)"/>'
                       % (SX(floor_hi), y + ROW_H / 2, SX(shp_hi), y + ROW_H / 2, color))
            svg.append(txt(SX(floor_lo) + 3, y - 12, T['w_floor'] % (floor_lo, floor_hi), 10.5, color, w='600', anchor='start'))
            svg.append(txt((SX(floor_hi) + SX(shp_hi)) / 2 + 16, y + ROW_H / 2 - 7, T['shaping'] % shp_hi, 9, color))
        cx = W - MR + 12
        cw = T['chip_w']
        svg.append('<rect x="%d" y="%.1f" width="%d" height="22" rx="11" fill="none" stroke="%s" stroke-width="1"/>' % (cx, y + ROW_H / 2 - 11, cw, color))
        svg.append(txt(cx + cw / 2, y + ROW_H / 2 + 4, chip, 10, color, w='600'))

    YAX = Y0 + 4 * (ROW_H + GAP) + 8
    svg.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1"/>' % (ML, YAX, ML + PW, YAX, C_MUT))
    for z in range(0, 151, 25):
        x = SX(z)
        svg.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (x, YAX, x, YAX + 4, C_MUT))
        svg.append(txt(x, YAX + 17, str(z), 10, C_MUT))
    svg.append(txt(ML + PW + 14, YAX + 17, 'z (mm)', 10, C_MUT, anchor='start'))
    for k, line in enumerate(T['note']):
        svg.append(txt(ML, YAX + 38 + 16 * k, line, 10, C_MUT, anchor='start'))

    svg.append('</svg>')
    return '\n'.join(svg)

for lang, name in (('zh', 'ladder_fig.svg'), ('en', 'ladder_fig_en.svg')):
    out = D('blog', 'assets', name)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(build(lang))
    print('written %s (%d bytes)' % (out, os.path.getsize(out)))
print('levels: carrier z=%.1f | sfo 85-114 (wrap->150) | lowfreq z=%.1f | floor %.1f-%.1f | shaping ->%.1f'
      % (z_carrier, z_lowfreq, floor_lo, floor_hi, shp_hi))
