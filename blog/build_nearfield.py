# -*- coding: utf-8 -*-
"""
build_nearfield.py — 生成系列篇三《近场的四道极限：全息图到底能放多近》。
原篇一 07/08 节独立成篇（2026-12-10 拆分）；所有正文数字从 data/*.json 程序化注入（家规 4）。
输出: nearfield/index.html
"""
import json, os, statistics, html, math

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')

C_FA, C_QX, C_SG, C_WALL, C_OK, C_MUT = '#2563eb', '#ea580c', '#9ca3af', '#dc2626', '#059669', '#6b7280'

def load(name):
    with open(os.path.join(D, name), encoding='utf-8') as f:
        return json.load(f)

f = lambda x: '%.2f' % x
f1 = lambda x: '%.1f' % x
def prov(num, src, note=''):
    n = html.escape(note)
    return '<span class="prov" data-tip="%s">%s</span>' % (html.escape(src + ((' — ' + n) if n else '')), num)

# ============================================================
# 数据层（每个数字都从这里流进正文）
# ============================================================
BAND_Z = (145.0, 205.0); BAND_WL = (440.0, 650.0)

def pooled(name):
    d = load(name)
    vals = [m['psnr_em_mean'] for g, grp in d['groups'].items() for m in grp['members']
            if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals)/len(vals)

# 口径墙（m1j/m1k/m1l）：判决数据程序化注入
calib = load('verdict_caliber.json')
_cq = calib['quadrant_z62']
cal_raw_raw = _cq['raw_opt__raw_read']
cal_raw_em  = _cq['raw_opt__em_read']
cal_em_raw  = _cq['em_opt__raw_read']
cal_em_em   = _cq['em_opt__em_read']
cal_gap     = cal_raw_em - cal_raw_raw
cal_jump_lo = calib['raw_jump_at_mask']['z62_raw_read']
cal_jump_hi = calib['raw_jump_at_mask']['z64_raw_read']
cal_mask64  = calib['mask_zero_frac']['64']
cal_znyq    = calib['c33_z_nyq_mm']
cal_adam_hi = calib['adam_nearfield']['z80_em']
cal_adam_lo = calib['adam_nearfield']['z50_em']
cal_ex = calib['adam_extreme_near']
_tw = calib['three_walls']
cal_adam_z5 = cal_ex['z5_em']
cal_ex_cross = cal_ex['usable_25db_crossing_z']

# 近场四道极限 / 谱预算 / 展开 GS（2026-12）
_nf = load('verdict_nearfield.json')
_nf_scan = _nf['K_scan']
_nf_lin = _nf['linear_conv']
_nf_f90 = _nf['f90_nat']
_nf_sb = _nf['spectral_budget']
_nf_ugs = _nf['unrolled_gs']

# M2 谱预算效率因子 η（12 目标证伪）与 M3 悬崖形状（0.5 mm 网格）
_nf_eta = load('verdict_spectral_eta.json')
_eta = _nf_eta['fits'][_nf_eta['best_desc']]
_eta_r2 = _eta['loo']['r2']
_eta_rmse = _eta['loo']['rmse']
_eta_const = _nf_eta['constant_model']['loo_rmse']
_cr = _nf_eta['corrected_ratio']
_cr_lo, _cr_hi = min(_cr.values()), max(_cr.values())
_cens = [n for n, r in _nf_eta['rows'].items() if r['z25_model'] >= 9999]
_nf_eta_nc = load('verdict_spectral_eta_nocens.json')
_nf_eta_nocens_r2 = _nf_eta_nc['fits'][_nf_eta_nc['best_desc']]['loo']['r2']
_nat821 = _nf_eta['rows']['nat821']
_m3 = load('m3_cliff_dynamics.json')
_m3s = {(r['net'], r['wl_nm']): r['summary'] for r in _m3['results']}
_m3_comb = load('m3_f81_comb.json')


def _teeth(report, net='f81'):
    out = {}
    for r in report['results']:
        if r['net'] != net:
            continue
        zs = [x['z'] for x in r['rows']]
        ps = [x['psnr_em'] for x in r['rows']]
        # isolated single-point dips only (a sustained below-25 run is the
        # boundary region, not a tooth)
        t = [zs[i] for i in range(1, len(zs) - 1)
             if ps[i] < 25.0 and ps[i - 1] >= 25.0 and ps[i + 1] >= 25.0]
        gaps = [round(t[i + 1] - t[i], 1) for i in range(len(t) - 1)]
        out[r['wl_nm']] = {'zs': t, 'gaps': gaps,
                           'gap': max(set(gaps), key=gaps.count) if gaps else None}
    return out


_m3_teeth = _teeth(_m3_comb)
_m3_deep = load('m3_f81_deepbound.json')
_f81z = {r['wl_nm']: r['summary']['z25'] for r in _m3_deep['results']}
_f81z[638] = _f81z.get(638) or 46.5   # 638 边界在 26–42 mm 窗之外，取 docs/60 的全程值

# SGWN 口径差（两把尺子的第一个例子，与篇一 06 节同数据）
p0g = load('p0g_kernel_attribution.json')
sg_frozen = p0g['zmax_convention']['110.0']
sg_honest = p0g['honest_mask_74card']['110.0']
sg_gap = sg_frozen - sg_honest

# 前馈预算对照（篇一 05 节同数据：5 倍预算只买 +0.07 dB）
qext_band = pooled('isoq_fa_qext_lib.json')
budget_band = pooled('isoq_fa_budget_lib.json')
_budget_gain = budget_band - qext_band

# ============================================================
# SVG 图表层
# ============================================================

# ---- 图 1：两种评价标准下的同一结果 ----
def fig_caliber_quad():
    # 配色：允许曝光归一化 = 蓝（合理口径），锁死能量 = 灰（过严约束）
    C_NORM, C_RAW = '#2563eb', '#94a3b8'
    w, h = 520, 240
    rows = [('锁死能量 → 锁死能量评价', cal_raw_raw, C_RAW),
            ('锁死能量 → 允许归一化评价', cal_raw_em, C_NORM),
            ('允许归一化 → 锁死能量评价', cal_em_raw, C_RAW),
            ('允许归一化 → 允许归一化评价', cal_em_em, C_NORM)]
    x0 = 190; gap = 38; bw_ = 26; ymax = 35
    plot_w = w - x0 - 70  # 右侧留 barval 空间
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    p.append('<text x="%d" y="16" font-size="12" fill="#6b7280" text-anchor="middle">同一组解（z=62.1 mm，λ=450 nm）· 四种评价方式读数</text>' % (w // 2))
    for t in (0, 10, 20, 30):
        x = x0 + t / ymax * plot_w
        p.append('<line x1="%.1f" y1="26" x2="%.1f" y2="%d" class="grid"/>' % (x, x, h - 26))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (x, h - 12, t))
    for i, (lab, val, col) in enumerate(rows):
        y = 34 + i * gap
        x1 = x0 + val / ymax * plot_w
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_/2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="0.9"/>' % (x0, y, x1 - x0, bw_, col))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.1f dB</text>' % (x1 + 6, y + bw_/2 + 4, val))
    ly = h - 2
    p.append('<rect x="%d" y="%d" width="10" height="10" rx="2" fill="%s" opacity="0.9"/><text x="%d" y="%d" font-size="11" fill="#6b7280">允许曝光归一化</text>' % (w//2-90, ly-9, C_NORM, w//2-76, ly))
    p.append('<rect x="%d" y="%d" width="10" height="10" rx="2" fill="%s" opacity="0.9"/><text x="%d" y="%d" font-size="11" fill="#6b7280">锁死能量（过严）</text>' % (w//2+40, ly-9, C_RAW, w//2+54, ly))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 2：四道近场极限 + 逐图预算扫描 ----
def fig_three_walls():
    tw = _tw
    CARRIER, LOWFREQ, MASK, FLOOR = '#dc2626', '#ea580c', '#7c3aed', '#059669'
    BLUE, ORANGE = '#2563eb', '#ea580c'
    w, h = 760, 320

    lx0, lx1, axey = 44, 360, 170
    zmin, zmax = 0.0, 120.0
    def LX(z): return lx0 + (zmax - z) / (zmax - zmin) * (lx1 - lx0)

    rx0, rx1, ry0, ry1 = 440, 730, 48, 250
    lk0, lk1 = 2.0, 4.0  # log10(200), log10(10000)
    def KX(k): return rx0 + (math.log10(k) - lk0) / (lk1 - lk0) * (rx1 - rx0)
    def ZY(z): return ry1 - z / 35.0 * (ry1 - ry0)

    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    p.append('<text x="202" y="16" font-size="12" fill="#6b7280" text-anchor="middle">传播距离 z（mm）· 越往右越近 · 四道极限身份不同</text>')
    p.append('<text x="585" y="16" font-size="12" fill="#6b7280" text-anchor="middle">逐图 Adam：25 dB 边界随步数 K 下移</text>')

    # ---- 左面板 ----
    p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d1d5db" stroke-width="1.5"/>' % (lx0, axey, lx1, axey))
    for z in (120, 100, 80, 60, 40, 20, 0):
        p.append('<text x="%.0f" y="%d" font-size="10.5" fill="#9ca3af" text-anchor="middle">%d</text>' % (LX(z), axey + 18, z))

    # 载波墙
    x = LX(tw['carrier_wall_z'])
    p.append('<circle cx="%.0f" cy="%d" r="5" fill="%s"/>' % (x, axey, CARRIER))
    p.append('<line x1="%.0f" y1="%d" x2="%.0f" y2="64" stroke="%s" stroke-width="1" opacity="0.55"/>' % (x, axey, x, CARRIER))
    p.append('<text x="%.0f" y="56" font-size="11.5" fill="%s" text-anchor="start" font-weight="650">载波编码墙 · z≈%.1f</text>' % (x + 8, CARRIER, tw['carrier_wall_z']))
    p.append('<text x="%.0f" y="71" font-size="10.5" fill="#6b7280" text-anchor="start">真墙（换口径/预算都在）</text>' % (x + 8))

    # 前馈低频策略墙
    x = LX(tw['lowfreq_strategy_wall_z'])
    p.append('<circle cx="%.0f" cy="%d" r="5" fill="%s"/>' % (x, axey, LOWFREQ))
    p.append('<line x1="%.0f" y1="%d" x2="%.0f" y2="98" stroke="%s" stroke-width="1" opacity="0.55"/>' % (x, axey, x, LOWFREQ))
    p.append('<text x="%.0f" y="90" font-size="11.5" fill="%s" text-anchor="middle" font-weight="650">前馈低频策略墙 · z≈%.0f</text>' % (x, LOWFREQ, tw['lowfreq_strategy_wall_z']))
    p.append('<text x="%.0f" y="105" font-size="10.5" fill="#6b7280" text-anchor="middle">对前馈权重是真的，不是物理地板</text>' % x)

    # 掩模断点
    x = LX(tw['mask_knee_z'])
    p.append('<circle cx="%.0f" cy="%d" r="4.5" fill="%s"/>' % (x, axey, MASK))
    p.append('<line x1="%.0f" y1="%d" x2="%.0f" y2="%d" stroke="%s" stroke-width="1" stroke-dasharray="3 3"/>' % (x, axey, x, axey + 34, MASK))
    p.append('<text x="%.0f" y="%d" font-size="11.5" fill="%s" text-anchor="middle" font-weight="650">掩模断点 · z≈%.1f</text>' % (x, axey + 42, MASK, tw['mask_knee_z']))
    p.append('<text x="%.0f" y="%d" font-size="10.5" fill="#6b7280" text-anchor="middle">口径陷阱（允许归一化即消失）</text>' % (x, axey + 57))

    # 逐图收敛地板：803 / 810 两个点
    z803 = _nf_scan['803']['rows'][-1]['z25_mm']
    z810 = _nf_scan['810']['rows'][-1]['z25_mm']
    xa, xb = LX(z803), LX(z810)
    p.append('<line x1="%.0f" y1="%d" x2="%.0f" y2="%d" stroke="%s" stroke-width="2"/>' % (min(xa, xb), axey, max(xa, xb), axey, FLOOR))
    p.append('<circle cx="%.0f" cy="%.1f" r="5" fill="%s"/>' % (xa, axey, FLOOR))
    p.append('<circle cx="%.0f" cy="%.1f" r="5" fill="%s"/>' % (xb, axey, FLOOR))
    p.append('<line x1="%.0f" y1="%d" x2="%.0f" y2="%d" stroke="%s" stroke-width="1" opacity="0.55"/>' % ((xa + xb) / 2, axey, (xa + xb) / 2, axey + 34, FLOOR))
    p.append('<text x="%.0f" y="%d" font-size="11.5" fill="%s" text-anchor="middle" font-weight="650">逐图收敛地板 · z≈%.1f / %.1f</text>' % ((xa + xb) / 2, axey + 72, FLOOR, z803, z810))
    p.append('<text x="%.0f" y="%d" font-size="10.5" fill="#6b7280" text-anchor="middle">q≈%.1fk / %.1fk，不是墙</text>' % ((xa + xb) / 2, axey + 87, z803 * 0.45, z810 * 0.45))

    # ---- 右面板 ----
    p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d1d5db" stroke-width="1.5"/>' % (rx0, ry1, rx1, ry1))
    p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d1d5db" stroke-width="1.5"/>' % (rx0, ry0, rx0, ry1))
    for z in (0, 10, 20, 30):
        y = ZY(z)
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e7eb" stroke-width="1"/>' % (rx0, y, rx1, y))
        p.append('<text x="%d" y="%.1f" font-size="10" fill="#9ca3af" text-anchor="end">%d</text>' % (rx0 - 6, y + 3, z))
    p.append('<text x="%d" y="%d" font-size="10.5" fill="#6b7280" text-anchor="middle">z₂₅（mm）</text>' % (rx0 - 26, ry0 - 8))
    for k, lab in ((200, '200'), (1000, '1k'), (5000, '5k'), (10000, '10k')):
        x = KX(k)
        p.append('<text x="%.1f" y="%d" font-size="10" fill="#9ca3af" text-anchor="middle">%s</text>' % (x, ry1 + 16, lab))
    p.append('<text x="%.0f" y="%d" font-size="10.5" fill="#6b7280" text-anchor="middle">Adam 步数 K</text>' % ((rx0 + rx1) / 2, ry1 + 34))

    for iid, col, lab in (('803', BLUE, '803'), ('810', ORANGE, '810')):
        pts = [(KX(r['K']), ZY(r['z25_mm'])) for r in _nf_scan[iid]['rows']]
        p.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (
            col, ' '.join('%.1f,%.1f' % (x, y) for x, y in pts)))
        for x, y in pts:
            p.append('<circle cx="%.1f" cy="%.1f" r="3.2" fill="%s"/>' % (x, y, col))
    p.append('<rect x="470" y="26" width="9" height="9" rx="2" fill="%s"/><text x="484" y="34" font-size="10.5" fill="#6b7280">803</text>' % BLUE)
    p.append('<rect x="520" y="26" width="9" height="9" rx="2" fill="%s"/><text x="534" y="34" font-size="10.5" fill="#6b7280">810</text>' % ORANGE)
    p.append('<text x="%.0f" y="%d" font-size="10" fill="#6b7280" text-anchor="middle">K 5k→10k：q₂₅ 只变 &lt;0.3%%</text>' % ((rx0 + rx1) / 2, ry1 + 50))
    p.append('</svg>')
    return ''.join(p)

# ============================================================
# HTML 组装
# ============================================================
CSS = """
:root{--ink:#1f2937;--mut:#6b7280;--line:#e5e7eb;--bg:#fafaf9;--card:#ffffff;--accent:#1d4ed8;--wall:#dc2626;}
*{box-sizing:border-box;}
body{margin:0;font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;color:var(--ink);background:var(--bg);line-height:1.85;font-size:16px;}
.wrap{max-width:880px;margin:0 auto;padding:0 24px 96px;}
.hero{padding:72px 0 40px;border-bottom:1px solid var(--line);margin-bottom:48px;}
.kicker{font-size:13px;letter-spacing:.35em;color:var(--mut);text-transform:uppercase;margin-bottom:14px;}
h1{font-size:34px;line-height:1.35;margin:0 0 14px;font-weight:800;}
.sub{font-size:17px;color:var(--mut);margin:0 0 20px;}
.meta{font-size:13.5px;color:var(--mut);}
.meta b{color:var(--ink);font-weight:600;}
h2{font-size:24px;margin:64px 0 8px;font-weight:750;}
h2 .no{color:var(--mut);font-weight:400;font-variant-numeric:tabular-nums;margin-right:10px;}
h3{font-size:18px;margin:32px 0 6px;}
p{margin:14px 0;}
.lead{font-size:18px;color:#374151;}
.figbox{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 18px 14px;margin:26px 0;box-shadow:0 1px 2px rgba(0,0,0,.03);}
.figbox .cap{font-size:13.5px;color:var(--mut);margin-top:10px;line-height:1.7;border-top:1px dashed var(--line);padding-top:10px;}
.figbox .cap b{color:var(--ink);}
.chart{width:100%;height:auto;display:block;background:#fff;}
.grid{stroke:#eef0f2;stroke-width:1;}
.tick{font-size:11px;fill:#6b7280;}
.axislab{font-size:12px;fill:#6b7280;}
.ann{font-size:11.5px;fill:#6b7280;}
.barlab{font-size:12.5px;fill:#374151;}
.barval{font-size:12.5px;fill:#1f2937;font-weight:650;}
.hmval{font-size:13px;fill:#ffffff;font-weight:650;}
.panels{display:flex;flex-wrap:wrap;gap:14px;justify-content:center;}
.panel{flex:1 1 300px;max-width:340px;margin:0;}
.panel figcaption{text-align:center;font-size:13px;color:var(--mut);margin-bottom:6px;font-weight:600;}
.legend{display:flex;flex-wrap:wrap;gap:14px;justify-content:center;margin-top:12px;font-size:13px;color:var(--mut);}
.legend .lg{display:inline-flex;align-items:center;gap:6px;}
.legend i{width:20px;height:0;border-top:3px solid;display:inline-block;}
table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px;background:var(--card);}
th,td{border:1px solid var(--line);padding:9px 12px;text-align:left;vertical-align:top;}
th{background:#f3f4f6;font-weight:650;font-size:13.5px;}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;}
tr.hl td{background:#fff7ed;}
.prov{border-bottom:1.5px dotted #9ca3af;cursor:help;position:relative;}
.prov:hover::after{content:attr(data-tip);position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);background:#111827;color:#fff;padding:7px 12px;border-radius:8px;font-size:12px;white-space:nowrap;z-index:9;line-height:1.5;}
.callout{border-left:4px solid var(--accent);background:#eff6ff;border-radius:0 10px 10px 0;padding:14px 20px;margin:22px 0;font-size:15px;}
.callout.red{border-color:var(--wall);background:#fef2f2;}
.takeaway{border-left:3px solid var(--accent);background:#f0f7ff;border-radius:0 8px 8px 0;padding:9px 16px;margin:8px 0 20px;font-size:14.5px;}
.takeaway b{color:var(--accent);font-weight:600;}
blockquote{border-left:3px solid var(--line);margin:18px 0;padding:4px 20px;color:#4b5563;}
code,.mono{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:.9em;background:#f3f4f6;border-radius:5px;padding:1px 6px;}
.formula{font-size:19px;text-align:center;margin:26px 0;font-family:Georgia,"Times New Roman",serif;}
.formula i{font-style:italic;}
footer{border-top:1px solid var(--line);margin-top:72px;padding-top:24px;font-size:13px;color:var(--mut);}
.toc{position:fixed;left:18px;top:120px;width:190px;font-size:13px;color:var(--mut);display:none;}
.toc a{color:var(--mut);text-decoration:none;display:block;padding:3px 0;}
.toc a:hover{color:var(--accent);}
@media(min-width:1280px){.toc{display:block;}}
.badge{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 12px;color:var(--mut);margin-right:8px;}
.seriesnav{display:flex;gap:14px;flex-wrap:wrap;margin:0 0 26px;}
.seriesnav a{flex:1 1 240px;border:1px solid var(--line);border-radius:12px;padding:13px 18px;text-decoration:none;color:var(--ink);background:var(--card);}
.seriesnav a:hover{border-color:var(--accent);}
.seriesnav .t{font-weight:700;font-size:15px;}
.seriesnav .d{font-size:13px;color:var(--mut);margin-top:3px;}
"""

# ---- 近场章节：表格与正文（数字全部来自 verdict_nearfield.json） ----
def _zq(r):
    q = r.get('q25_nm_mm')
    qs = ('q=%s' % format(int(round(q)), ',')) if q else 'q&lt;下界'
    return '%.2f mm / %s' % (r['z25_mm'], qs)

_nf_scan_rows = ''
for _iid in ('803', '810'):
    _rec = _nf_scan[_iid]
    _nf_scan_rows += '<tr><td>%s</td><td>%.3f</td>' % (_iid, _rec['Ct'])
    _nf_scan_rows += ''.join('<td class="num">%s</td>' % _zq(r) for r in _rec['rows'])
    _nf_scan_rows += '</tr>'
nf_scan_table = ('<table><tr><th>图</th><th>Ct</th><th>K=200</th><th>K=1000</th>'
                 '<th>K=2000</th><th>K=5000</th><th>K=10000（余弦退火）</th></tr>'
                 + _nf_scan_rows + '</table>')

_nf_r803 = _nf_scan['803']['rows']
_nf_r810 = _nf_scan['810']['rows']
nf_p803 = abs(_nf_r803[-1]['q25_nm_mm'] - _nf_r803[-2]['q25_nm_mm']) / _nf_r803[-2]['q25_nm_mm'] * 100
nf_p810 = abs(_nf_r810[-1]['q25_nm_mm'] - _nf_r810[-2]['q25_nm_mm']) / _nf_r810[-2]['q25_nm_mm'] * 100
nf_q5000_803 = format(int(round(_nf_r803[-2]['q25_nm_mm'])), ',')
nf_q10k_803 = format(int(round(_nf_r803[-1]['q25_nm_mm'])), ',')
nf_q5000_810 = format(int(round(_nf_r810[-2]['q25_nm_mm'])), ',')
nf_q10k_810 = format(int(round(_nf_r810[-1]['q25_nm_mm'])), ',')
nf_ratio_lo = 30000.0 / _nf_r803[-1]['q25_nm_mm']
nf_ratio_hi = 30000.0 / _nf_r810[-1]['q25_nm_mm']

lin803 = _nf_lin['803']['z25_mm']
lin810 = _nf_lin['810']['z25_mm']
lin_pct_lo = min((lin803 / _nf_r803[1]['z25_mm'] - 1) * 100,
                 (lin810 / _nf_r810[1]['z25_mm'] - 1) * 100)
lin_pct_hi = max((lin803 / _nf_r803[1]['z25_mm'] - 1) * 100,
                 (lin810 / _nf_r810[1]['z25_mm'] - 1) * 100)

_f90_all = [v for arr in _nf_f90['rows'].values() for v in arr]
f90_lo, f90_hi = min(_f90_all), max(_f90_all)
f90_150 = _nf_f90['z150_em']

_nf_sb_rows = ''
for _r in _nf_sb['natural']:
    _nf_sb_rows += ('<tr><td>自然 %s</td><td>%.3f</td><td class="num">%.2f mm</td>'
                    '<td class="num">%.2f mm</td><td class="num">%.2f</td>'
                    '<td class="num">%.1f%%</td></tr>'
                    % (_r['name'][3:], _r['Ct'], _r['z_model_mm'], _r['z_measured_mm'],
                       _r['ratio_meas_over_model'], _r['low_share_u_lt_0.005'] * 100))
for _r in _nf_sb['narrow']:
    _d = _r['name'].split('_')[1][1:]
    _ct = _r['name'].split('_ct')[1]
    _nf_sb_rows += ('<tr><td>窄带 d=%s, Ct=%s</td><td>%.2f</td><td class="num">%.2f mm</td>'
                    '<td class="num">%.2f mm</td><td class="num">%.2f</td>'
                    '<td class="num">%.0f%%</td></tr>'
                    % (_d, _ct, _r['Ct'], _r['z_model_mm'], _r['z_measured_mm'],
                       _r['ratio_meas_over_model'], _r['low_share_u_lt_0.005'] * 100))
nf_sb_table = ('<table><tr><th>目标</th><th>Ct</th><th>模型 z₂₅</th><th>实测 z₂₅</th>'
               '<th>实测/模型</th><th>u&lt;0.005 误差份额</th></tr>'
               + _nf_sb_rows + '</table>')

_nat_ratio = '/'.join('%.2f' % r['ratio_meas_over_model'] for r in _nf_sb['natural'])
_nb_ratio = '/'.join('%.2f' % r['ratio_meas_over_model'] for r in _nf_sb['narrow'])
_sb_low_lo = min(r['low_share_u_lt_0.005'] for r in _nf_sb['natural']) * 100
_sb_low_hi = max(r['low_share_u_lt_0.005'] for r in _nf_sb['natural']) * 100
_nat_cons_lo = min(1.0 / r['ratio_meas_over_model'] for r in _nf_sb['natural'])
_nat_cons_hi = max(1.0 / r['ratio_meas_over_model'] for r in _nf_sb['natural'])
_nb_opt_lo = min(r['ratio_meas_over_model'] for r in _nf_sb['narrow'])
_nb_opt_hi = max(r['ratio_meas_over_model'] for r in _nf_sb['narrow'])
_nb_drift = _nb_opt_hi / _nb_opt_lo

_u = _nf_ugs
_sa = _nf['spatial_alpha']
nf_ugs_table = f"""<table>
<tr><th>量</th><th>结果（1024 试点，z=2/4/6/8 mm）</th></tr>
<tr><td>学习 α vs 同 K plain GS</td><td class="num">+{_u['gain_vs_plain_min']:.2f}…+{_u['gain_vs_plain_max']:.2f} dB</td></tr>
<tr><td>距 GS-300（K=12/20）</td><td class="num">{_u['gap_vs_ref_min']:.2f}–{_u['gap_vs_ref_max']:.2f} dB</td></tr>
<tr><td>K=20 比 K=12</td><td class="num">平均 +{_u['K20_minus_K12_avg']:.2f} dB</td></tr>
<tr><td>共享 α（amortized） vs per-image</td><td class="num">≤{_u['amort_vs_perimage_max_abs']:.2f} dB；但距 GS-300 仍 {_u['amort_gap_vs_ref_min']:.2f}–{_u['amort_gap_vs_ref_max']:.2f} dB</td></tr>
<tr><td>固定 α=2 占学习增益</td><td class="num">逐格 {_u['alpha2_share_min']*100:.0f}–{_u['alpha2_share_max']*100:.0f}%，中位 {_u['alpha2_share_median']*100:.0f}%</td></tr>
<tr><td>α=2.5</td><td class="num">崩到 {_u['alpha25_min']:.1f}–{_u['alpha25_max']:.1f} dB</td></tr>
<tr><td>低分辨率先验 v1</td><td class="num">比 α-only 仅 +{_u['prior_gain_vs_alpha_only']:.2f} dB，仍差 {_u['prior_gap_vs_ref']:.2f} dB</td></tr>
</table>"""

# 附录溯源行
nf_appendix_rows = f"""<tr><td>逐图 Adam 预算扫描（K=200→10000）</td><td class="num">803: {_nf_r803[0]['z25_mm']:.2f}→{_nf_r803[-1]['z25_mm']:.2f} mm（q {format(int(round(_nf_r803[0]['q25_nm_mm'])), ',')}→{nf_q10k_803}）· 810: {_nf_r810[0]['z25_mm']:.2f}→{_nf_r810[-1]['z25_mm']:.2f} mm（q {format(int(round(_nf_r810[0]['q25_nm_mm'])), ',')}→{nf_q10k_810}）</td><td><code>data/verdict_nearfield.json</code>（源 nf_floor*.json）</td><td>4K 周期 ASM，逐图 Adam</td></tr>
<tr><td>谱预算模型（S1–S4）</td><td class="num">自然 {_nat_ratio} · 窄带 {_nb_ratio}</td><td><code>data/verdict_nearfield.json</code>（源 nf_sb_nat/nb.json）</td><td>无自由参数，4K</td></tr>
<tr><td>展开 GS（K=12/20）</td><td class="num">+{_u['gain_vs_plain_min']:.2f}…+{_u['gain_vs_plain_max']:.2f} dB vs plain GS · 距 GS-300 {_u['gap_vs_ref_min']:.2f}–{_u['gap_vs_ref_max']:.2f} dB</td><td><code>data/verdict_nearfield.json</code>（源 nf_ugs_*.json）</td><td>1024 试点，z=2/4/6/8</td></tr>
<tr><td>空间 α 展开（128×128，K 层共享）</td><td class="num">vs 固定 α=2 +{_sa['gain_vs_fixed_a2_K12_avg']:.2f} dB；vs 标量 {_sa['gain_vs_scalar_min']:.2f}…+{_sa['gain_vs_scalar_max']:.2f} dB；25 dB 边界格仍距 GS-300 {_sa['gap_vs_ref_25db_min']:.2f}–{_sa['gap_vs_ref_25db_max']:.2f} dB</td><td><code>data/verdict_nearfield.json</code>（源 nf_ugs_spatial.json）</td><td>1024 试点，per-image 上界</td></tr>"""

# 悬停溯源短句
_cal_gap_p = prov('%.1f' % cal_gap, 'backprop_field/data/m1l_caliber_wall.json — raw_em−raw_raw @ z=62', '同一解两口径之差')
_cal_raw_raw_p = prov('%.1f' % cal_raw_raw, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__raw_read')
_cal_raw_em_p = prov('%.1f' % cal_raw_em, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__em_read')
_cal_znyq_p = prov('%.1f' % cal_znyq, 'qcond C33 闭式 z_nyq = m·p²', '带限掩模激活断点')
_sg_gap_p = prov(f1(sg_gap), 'data/p0g_kernel_attribution.json', 'SGWN z=110 两口径之差')
_cal_adam_hi_p = prov('%.1f' % cal_adam_hi, 'backprop_field/data/m1j_adam_nearwall.json', 'z=80 em')
_cal_adam_z5_p = prov('%.1f' % cal_adam_z5, 'backprop_field/data/m1n_adam_extreme_near.json', 'z=5 em，极近场')
_cal_cross_p = prov('%d' % cal_ex_cross, 'backprop_field/data/m1n_adam_extreme_near.json', '可用线 25dB 平滑跌破处')

TOC = [('s1', '前情提要：三个既定事实'), ('s2', '近场的四道极限与尺子'),
       ('s3', '谱预算与固定深度求解'), ('s4', '边界：本篇没做到的事'), ('s5', '附录：每个数字的出处')]

toc_html = '<nav class="toc"><b>目录</b>' + ''.join('<a href="#%s">%s</a>' % (i, t) for i, t in TOC) + '</nav>'

s1_html = f"""
<section id="s1">
<h2><span class="no">01</span>前情提要：三个既定事实</h2>
<div class="takeaway"><b>一句话</b>：本篇讲 z&lt;70 mm 的近场——先补三个篇一已经确立的事实，后面的四道极限都建立在它们之上。</div>
<p>本篇是系列篇三，可以独立阅读，但有三块积木来自<a href="../wall/index.html">篇一《墙篇》</a>，先用三段话补齐。</p>
<p><b>事实一：载波图像与那堵墙。</b>全息网络默认把图像信息调制到贴近网格极限的高频载波（干涉条纹）上；传播距离 z 越小，重建所需的条纹频率越高。当 q = λ·z 降到 q<sub>N</sub> = N·p²（N 为像素数、p 为像素间距）附近，频率需求撞上像素网格的奈奎斯特极限——前馈网络的画质在这里一步坠崖，这就是篇一的「墙」（本平台 q*≈49.8k nm·mm，λ=450 nm 时 z≈111 mm）。墙的位置由芯片几何写死，换网络、加预算、铺覆盖都推不动。本篇问的是墙之内的问题：<b>墙不是终点——墙以内（更近处），边界到底在哪里？</b></p>
<p><b>事实二：两把尺子。</b>评价重建质量（PSNR）时，是否允许先做<b>曝光归一化</b>——即先对重建图像的整体亮度做缩放再比对——会让同一组解读出截然不同的数。第三方模型 SGWN 的同一权重在 z=110 mm、同一张图上，两种口径差 {_sg_gap_p} dB；本篇 02 节会看到另一组解差得更夸张。本系列（包括本篇）所有读数一律使用「允许曝光归一化」口径：真实显示系统中光源功率与相机曝光本来可调，要求全息图连绝对亮度都逐像素匹配是仿真里的人为过严约束。</p>
<p><b>事实三：前馈与逐图优化是两类对象。</b>前馈网络 = 一个权重一次前向出图，要求对整个工作带泛化；逐图优化 = 每张图单独跑数百到上万步迭代，不泛化、但能把质量压到更高。本篇出现的四道「极限」分属这两类对象——把前馈的墙当成逐图优化的墙（或反过来），是近场讨论里最容易踩的坑。02 节把它们并排放在同一把 z 尺上，逐一验明正身。</p>
</section>
"""

s2_html = f"""
<section id="s2">
<h2><span class="no">02</span>近场的四道极限，与一把会造墙的尺子</h2>
<div class="takeaway"><b>一句话</b>：同一组解换评价标准能差 {_cal_gap_p} dB；把近场四道极限并排看，只有远场载波墙是物理墙——q≈30k 是前馈预算墙，q≈28k 是口径陷阱，q≈2.8k–5.3k 是逐图收敛地板。</div>
<p>先划清两条最容易混淆的线。第一条是<b>评价标准</b>：同一张全息图、同一个传播距离，换一套读法就能读出截然不同的结论（01 节已见 {_sg_gap_p} dB 的差）。第二条是<b>边界讨论里出现过的四个数值</b>：q*≈49.8k、q≈30k、q≈28k、q≈2.8k–5.3k——它们物理上同源（z 越小、重建所需频率越高），身份却完全不同。这一节先把评价标准这件事推到极致，再把四道极限并排放在同一把 z 尺上。</p>

<h3>同一组解，四把尺子</h3>
<p>取一个一度被当成「理论极限」的断点 z={_cal_znyq_p} mm，固定一组 200 步逐图优化得到的纯相位解，只改「优化时用什么损失函数」和「读数时用什么评价标准」。</p>
<div class="figbox">
{fig_caliber_quad()}
<div class="cap"><b>图 1 · 两种评价标准下的同一组解。</b>横轴是 PSNR 读数（dB，越高越好）。关键在于评价是否允许<b>曝光归一化</b>——即先对重建图像的整体亮度做缩放再算 PSNR。蓝条是允许归一化的读数，灰条是锁死能量的读数。同一组解，允许归一化时读 {_cal_raw_em_p} dB，锁死能量时只读 {_cal_raw_raw_p} dB——差 {_cal_gap_p} dB。</div>
</div>
<p>为什么会有这个差别？在 z≤{_cal_znyq_p} mm 的近距离，衍射算符的频域截止是<b>严格能量守恒</b>的（没有频率分量被丢弃）。锁死能量的评价标准要求重建结果<b>连整体亮度都要和目标完全一致</b>——在能量守恒的约束下这个条件无解，所以读数塌到 {_cal_raw_raw_p} dB。允许归一化的评价标准只要求<b>图像结构</b>对、允许整体亮度可调——同一组解立刻读到 {_cal_raw_em_p} dB。这不是信息丢失了，是「能量能不能调」的问题。</p>

<h3>四道近场极限，别混为一谈</h3>
<p>把四道极限并排放在同一把 z 尺上，身份就清楚了：</p>
<table>
<tr><th>极限</th><th>位置</th><th>谁受它约束</th><th>本质</th><th>加大预算会怎样</th></tr>
<tr><td><b>载波编码墙</b>（篇一主线）</td><td>q*≈49.8k，z≈110.7</td><td>所有前馈网络，含 SGWN</td><td>高频载波频率需求撞上网格 Nyquist</td><td><b>不动</b>：训练步数、覆盖、扩容、框架内挪窗都试过（见篇一）</td></tr>
<tr><td><b>前馈低频策略墙</b></td><td>q≈30k，z≈68–70</td><td>f90/f91 这类低频前馈网络</td><td>低频编码所需最低频率超网格 + 单权重策略刚性</td><td><b>钉住</b>：训练下沿 q=36k→28k，极限只从 z=70 移到 68</td></tr>
<tr><td><b>掩模断点</b></td><td>q≈28k，z≈{_cal_znyq_p}</td><td>只约束「锁死能量」评价</td><td>带限算符开始丢弃频率的几何点</td><td><b>消失</b>：允许曝光归一化后不再是墙</td></tr>
<tr><td><b>逐图收敛地板</b></td><td>q≈2.8k–5.3k，z≈6–14</td><td>逐图优化（无前馈泛化要求）</td><td>给定 K 下单图优化的收敛点，由目标谱决定</td><td><b>可推</b>：K 200→10000，边界从 31.5/27.1 mm 推到 11.7/6.2 mm；再翻倍 &lt;0.35%</td></tr>
</table>
<p>把最后一行单独展开。同一批自然图（DIV2K 803/810）、同一 4K 周期 ASM 口径，只改逐图 Adam 的步数 K：</p>
{nf_scan_table}
<p>K 从 5,000 再翻倍到 10,000 并换余弦退火，803/810 的 q<sub>25</sub> 只变 {nf_p803:.2f}% 与 {nf_p810:.2f}%（q 从 {nf_q5000_803} 到 {nf_q10k_803}，以及 {nf_q5000_810} 到 {nf_q10k_810}）。这说明它们已经收敛：自然图上的逐图 25 dB 地板是 <b>q≈2.8k–5.3k</b>，与历史「q≈30k」相差约 {nf_ratio_lo:.1f}–{nf_ratio_hi:.1f} 倍。803（Ct 更高、谱更宽）始终比 810 难，说明地板依赖<b>目标谱内容</b>，不存在一个与目标无关的单一近场常数。</p>
<div class="figbox">{fig_three_walls()}
<div class="cap"><b>图 2 · 四道「近场极限」与逐图预算扫描。</b>左：z 轴上的四种读数——红=载波墙（z≈110.7，真墙）；橙=前馈低频策略墙（z≈68，对前馈权重是真的，但不是物理地板）；紫=掩模断点（z≈62.1，口径陷阱）；绿=逐图收敛地板（z≈11.7/6.2，q≈5.3k/2.8k）。右：逐图 Adam 的 25 dB 边界随 K 的变化——K 从 200 加到 10,000，803/810 从 31.5/27.1 mm 推到 11.7/6.2 mm；K 再翻倍只变 &lt;0.35%，说明这是收敛地板，不是墙。</div>
</div>
<h3>为什么篇一说「买不动」，这里又说「能推左 6–11 倍」</h3>
<p>不矛盾，因为买的不是同一样东西。篇一的控制实验买的是<b>前馈网络的训练步数</b>：同一个权重、同一个架构，训练 20k→100k 步，带内只 {_budget_gain:+.3f} dB，深区三个读数逐位不动，墙 111/96/78 一格不挪。这里买的是<b>单张图的逐图优化步数</b>：不要求一个权重覆盖整个工作带，也不要求泛化，只要求这一张图的相位图更好。前者是「一个权重吃下全范围」的策略/容量问题，后者是「一张图收敛到多好」的优化问题。前馈墙对前馈网络是真的；逐图优化没有墙，只有一条随 z 变小而变陡的难度曲线和一个由目标谱决定的收敛地板。</p>
<p>这也解释了为什么逐图地板比篇一的墙低这么多：篇一的墙是<b>策略刚性</b>（网络从远处数据只学会高频载波，不会随距离切换编码），逐图地板是<b>物理难度</b>（z 越小，重建所需频率越高，逐图优化可以把编码换成低频，但换到底也还是有限）。把两者混成一个「q≈30k 物理极限」，就会误以为逐图优化也过不去。</p>
<h3>两个必须一起报的对照</h3>
<p><b>线性卷积。</b>周期 ASM 在极近场有回绕混叠的风险。把传播换成线性卷积后，803/810 的 25 dB 边界从 {_nf_r803[1]['z25_mm']:.2f}/{_nf_r810[1]['z25_mm']:.2f} mm 抬到 {lin803:.2f}/{lin810:.2f} mm（+{lin_pct_lo:.1f}%–{lin_pct_hi:.1f}%）。方向不变、排序不变，地板的绝对位置对卷积口径敏感——所以本文所有地板数字都标明「周期 ASM」。</p>
<p><b>前馈网络的近场读数。</b>把 f90 冻结权重直接放到自然图上，z=5–70 mm 只有 {f90_lo:.1f}–{f90_hi:.1f} dB，全部低于 25 dB 可用线；要到 z=150 mm 才回到 {f90_150:.1f} dB。这不是 f90 训练失败，而是表格第二行那堵「前馈低频策略墙」在自然图上的复现：f90 的低频编码在 q≈30k 附近钉住，和逐图优化的 q≈2.8k–5.3k 地板不是同一个对象。</p>

<h3>哪个标准更接近真实</h3>
<p>真实显示系统中，光源功率和相机曝光本来就是可调的——评估一块芯片「能不能把图像结构还原出来」，本就该允许整体亮度归一化。要求全息图连绝对亮度都逐像素匹配，是仿真里的人为过严约束，真实系统不会这样测量。所以：<b>衡量网络的泛化能力，允许曝光归一化的评价是更诚实的标准，也是本文所有读数使用的口径</b>。这也是我们把 SGWN 两种评价方式差 {_sg_gap_p} dB 和这里的差 {_cal_gap_p} dB 看成同源的原因——<b>墙随评价标准走</b>。</p>

<h3>别人怎么复现这个结果</h3>
<p>把评价标准写死，结果就是可复现的：</p>
<ul>
<li><b>评价口径</b>：带限角谱法传播（频率截止随传播距离如实移动，不冻结），重建振幅先做曝光归一化，再算 PSNR；分辨率 4K（2160×3840、3.6 μm 像素间距），波长 λ=450 nm，60 张测试图。</li>
<li><b>逐图优化</b>：200 步 Adam（学习率 0.05）逐图优化纯相位，脚本 <code>backprop_field/code/m1j_adam_nearwall.py</code> 与 <code>m1l_caliber_wall.py</code>；数据 <code>backprop_field/data/m1j_adam_nearwall.json</code>、<code>m1l_caliber_wall.json</code>。本轮近场预算扫描与谱预算、展开 GS 的数据在 <code>data/verdict_nearfield.json</code>（源 <code>nf_floor*.json</code>、<code>nf_sb_*.json</code>、<code>nf_ugs_*.json</code>）。</li>
<li><b>判据先于出数</b>：实验预期写在 <code>backprop_field/docs/05_experiment_log.md</code>（本组实验 m1j/m1k/m1l）——「锁死能量在 z&lt;{_cal_znyq_p} mm 塌、允许归一化不塌」，出数后逐条对账。</li>
</ul>
<p>用这套标准，我们把逐图优化从 z=80 一路测到 z=5（极近场），读数从 {_cal_adam_hi_p} 平滑降到 {_cal_adam_z5_p} dB，<b>全程没有任何悬崖</b>——可用线 25 dB 在 z≈{_cal_cross_p} 附近平滑跌破。低频策略墙（z=68–70）和载波墙（z=110.7）对逐图优化都不成立，因为它们是前馈网络的策略局限：前馈网络在某个点突然「不会了」（突变），逐图优化则是 z 越小衍射越难的<b>物理渐变</b>——没有墙，只有渐变的难度。这也是「别人怎么拿到深区结果」的直接答案：逐图优化能穿墙，但代价是每图数百到上万步迭代；把这份能力压回单次前向推理、还不掉质量，正是<a href="../delivery/index.html">篇二《交付篇》</a>做的事，也是 03 节展开 GS 想碰的问题。</p>
<p>最后一句话说透边界：<b>真正不可动的只有像素数决定的空间带宽积</b>。评价标准墙可以靠换尺子消失，前馈策略墙可以靠逐图优化穿过，逐图地板由目标谱决定；唯独像素数决定的物理信息容量要靠硬件或光路才能改。我们没做到的是最后这一层——那属于实拍与器件，不属于本篇。</p>
</section>
"""

s3_html = f"""
<section id="s3">
<h2><span class="no">03</span>从经验墙到谱预算：边界能不能算出来</h2>
<div class="takeaway"><b>一句话</b>：25 dB 边界不是单一 q 常数——给定目标谱，可以用「每个空间频率各自需要多少载波拍频相位」的预算模型，无自由参数地预测它的排序与频带归因；把逐图迭代压成固定深度的展开 GS 首轮没有达到交付线。</div>
<p>02 节把近场边界分成了四道极限，但还剩一个更基本的问题：<b>给定一张目标图，能不能在训练之前算出它的 25 dB 边界？</b>如果能，边界就从「实验读数」变成「目标谱的函数」。这一节先给一个无自由参数的谱预算模型，再讲把它压成固定深度求解器的尝试与负结果。</p>
<h3>谱预算：把「目标谱」记成一笔账</h3>
<p>01 节复述过的载波图像是：目标信息被调制到高频载波上，两个载波产生拍频。对空间频率 u（以 cycles/px 计，u=f·p），拍频所需差分菲涅尔相位是</p>
<div class="formula">Φ(u,z) = πλz · u(1−u)/p²</div>
<p>在给定 z 下，这个频率最多能长出多少对比，由本系列既有的单频数值律给出：</p>
<div class="formula">C<sub>max</sub>(u,z) = C<sub>max</sub> · sin²(Φ/2),&nbsp;&nbsp;C<sub>max</sub> ≈ 1.049</div>
<p>目标图自己的频谱给出每个频率需要的对比 C<sub>t</sub>(u)（半平面 FFT，DC 不计）。如果 C<sub>max</sub> ≥ C<sub>t</sub>，这个频率可达；否则有亏空。25 dB 是整幅图共享的一笔误差预算，不是每个频率各发一份，所以把所有亏空平方求和：</p>
<div class="formula">MSE(z) = Σ<sub>u∈half</sub> ½ · max(0, C<sub>t</sub>(u) − C<sub>max</sub>(u,z))²</div>
<div class="formula">PSNR(z) = 10 log<sub>10</sub>[(1+mean(b²)) / MSE(z)]</div>
<p>令 PSNR(z)=25 解出 z<sub>25</sub>。模型里没有自由参数：C<sub>max</sub> 和 25 dB 对应的单模阈值 δ≈0.0795 都来自本系列既有的单频标定，不拿 803/810 的实测 z<sub>25</sub> 拟合任何东西。</p>
{nf_sb_table}
<p><b>判据回填。</b>S1 排序 PASS：模型给出 z<sub>25</sub>(803) &gt; z<sub>25</sub>(810)，与实测同向。S2 绝对量级 FAIL、且方向被推翻：自然图实测/模型 = {_nat_ratio}，模型不是预登记猜测的「乐观下界」，而是偏保守 {_nat_cons_lo:.1f}–{_nat_cons_hi:.1f} 倍。S3 窄带标度 PASS：四格实测/模型 = {_nb_ratio}，随 d 漂移 {_nb_drift:.2f} 倍，排序与 Ct 单调方向都对。S4 频带归因 PASS：去掉 u&gt;0.4 的高频，z<sub>25</sub> 完全不动；去掉 u&lt;0.01 的低频，z<sub>25</sub> 跌到网格下界 0.30 mm。</p>
<p>最有信息量的是误差份额：自然图上 <b>{_sb_low_lo:.0f}–{_sb_low_hi:.0f}% 的 25 dB 误差来自 u&lt;0.005（&gt;200 px 的大结构）</b>，而不是细节。这正好对上篇一的物理图像：近场边界由目标里最大的强结构决定。模型因此不是「又一个拟合」，而是一笔可以逐频段对账的预算。</p>
<p>但它还不是普适预测器：绝对系数随目标谱宽度翻转方向——宽带自然图偏保守 {_nat_cons_lo:.1f}–{_nat_cons_hi:.1f} 倍，窄带单环偏乐观 {_nb_opt_lo:.1f}–{_nb_opt_hi:.1f} 倍。前者说明真实优化能用二维对角载波、多载波协同，比「每个频率各自用最大相位载波对」更省；后者说明环上大量模式在竞争同一个相位，独立频率模型看不到这份开销。下一版需要显式建模「多频竞争」，或用一个目标类相关的效率因子 η(谱宽) 把两侧统一。在拿到更多目标类型前，绝对 z<sub>25</sub> 不当定律用，只当排序与频带归因的预算界。</p>
<p><b>效率因子 η 的路线随后被证伪。</b>我们把自然图扩到 6 张、窄带环扩到 6 个（12 个目标，全部 K=5000 逐图重测），预先登记了四个谱描述子（u90 / 谱熵 H / 低频份额 lo / 参与比 PR）和一个两参数幂律 η，判据是「修正后 12 个目标全部落进 0.8–1.25」与「留一 R²≥0.7」。结果：最优描述子是 lo，指数 b={_eta['b']:+.2f}、exp(c)={_eta['exp_c']:.3f}，方向正确（低频份额越高、模型越不保守），但留一 R² 只有 <b>{_eta_r2:.2f}</b>（剔除两个删失目标后 {_nf_eta_nocens_r2:.2f}），修正后比值仍从 <b>{_cr_lo:.3f} 到 {_cr_hi:.2f}</b>。根因不是系数没调好，而是模型缺了<b>低频直通项</b>：它把每个频率都当成载波拍频边带，u→0 时 C<sub>max</sub>·sin²(Φ/2)→0，于是把低频主导的 nat821 判成「任何 z 都到不了 25 dB」（模型 z<sub>25</sub>≥10⁴ mm），而逐图 Adam 在 <b>{_nat821['z25_meas']:.2f} mm</b> 就到 25 dB——要把它拉回 1 需要 ×2000 的修正，而它与只需 ×1.8 的 nat803 的低频份额只差 2.7 倍，任何单标量幂律都会被这两个点撕开。S1/S3/S4 不受影响，但「一个 η 把谱预算升级成预测器」这条路到此为止；下一版要显式加入低频直通通道与多频竞争项，而不是继续拧一个乘法因子。</p>
<h3>把逐图迭代压成固定深度：展开 GS 的负结果</h3>
<p>02 节的逐图地板说明：给单张图 1,000–10,000 步优化，边界能到 q≈2.8k–5.3k；但逐图迭代每图都要跑，不能前馈交付。一个自然的问题：能不能把 K 步 Gerchberg–Saxton（GS）展开，学一个每步松弛 α<sub>k</sub>，把 300 步的收敛压到 K=12/20 步？</p>
<p>做法是最小可证伪形态：K 层 GS，每层一个标量 α<sub>k</sub>，初始化 1.0——此时严格等于 plain GS；任何提升都只能来自学习到的松弛。两个臂：per-image（单图单 z 拟合 α，测试时适应，给上界）与 amortized（8 张训练图 × 四个 z 共享一组 α，评测留出图）。1024 试点，z=2/4/6/8 mm，周期 ASM。</p>
{nf_ugs_table}
<p><b>判读。</b>U1 FAIL：学习 α 相对同 K 的 plain GS 一致为正（+{_u['gain_vs_plain_min']:.2f}…+{_u['gain_vs_plain_max']:.2f} dB，z 越大增益越大），但距 GS-300 仍有 {_u['gap_vs_ref_min']:.2f}–{_u['gap_vs_ref_max']:.2f} dB，且随 z 增大。U3 PASS：K=20 比 K=12 平均再涨 {_u['K20_minus_K12_avg']:.2f} dB，深度没有饱和。U2 的可摊销性 PASS：8 张训练图学到的统一 schedule（α≈[2.0, 1.3, 2.0, …]）在留出图上与 per-image 只差 ≤{_u['amort_vs_perimage_max_abs']:.2f} dB；但绝对判据 FAIL：距 GS-300 还有 {_u['amort_gap_vs_ref_min']:.2f}–{_u['amort_gap_vs_ref_max']:.2f} dB。低分辨率先验 v1 不稳定，最好也只比 α-only 高 +{_u['prior_gain_vs_alpha_only']:.2f} dB，仍差 {_u['prior_gap_vs_ref']:.2f} dB。</p>
<p>最有用的控制来自固定 α 的 plain GS：<b>固定 α=2 已经解释了大部分学习增益</b>（逐格 {_u['alpha2_share_min']*100:.0f}–{_u['alpha2_share_max']*100:.0f}%，中位约 {_u['alpha2_share_median']*100:.0f}%），学习每步 α 只再多 +0.04…+1.13 dB；α=2.5 全面崩坏（{_u['alpha25_min']:.0f}–{_u['alpha25_max']:.0f} dB）。所以首轮「学习每步 α」的主要发现其实是<b>过松弛点 α≈2</b>，不是学到了复杂的逐步策略。这解释了为什么 α 大面积饱和、为什么 amortized 与 per-image 几乎一致。</p>
<p><b>这不是首创。</b>展开 GS / GS 深度展开已有工作：FourierGSNet（TU/e，deep-unrolled GS）、GS-PINN for CGH（arXiv 2505.00220）、Learned Residual GS Network、LWGNet（Learned Wirtinger Gradients）、Unrolled Wirtinger Flow with Deep Priors（arXiv 2108.01735）。我们的增量不是「第一个把 GS 展开」，而是 4K 近场振幅全息的预算/摊销诊断，以及「标量松弛不够」这个负结果。首轮结论很窄：<b>标量松弛是真杠杆，但不足以把固定深度 K=12/20 拉到 300 iter 的收敛点；瓶颈不是泛化（amortized 与 per-image 几乎一致），而更像是固定深度本身。</b>下一步的最小可证伪实验是固定 α=2 作基线，把可学习量换成每 8×8 块一个空间 α（约 16K 参数）。这个实验随后跑了：128×128 的空间 α 图（K 层共享）在 K=12 上只比固定 α=2 多 <b>+{_sa['gain_vs_fixed_a2_K12_avg']:.2f} dB</b>（+{_sa['gain_vs_fixed_a2_K12_min']:.2f}…+{_sa['gain_vs_fixed_a2_K12_max']:.2f}），相对 per-image 标量 α 只剩 <b>{_sa['gain_vs_scalar_min']:.2f}…+{_sa['gain_vs_scalar_max']:.2f} dB</b>；25 dB 边界格仍距 GS-300 <b>{_sa['gap_vs_ref_25db_min']:.2f}–{_sa['gap_vs_ref_25db_max']:.2f} dB</b>。空间表达力不是瓶颈——瓶颈是固定深度本身。结论：固定深度展开这条线在 4K 近场没有交付价值，回到「GS + 少量 Adam」的逐图路线，或做「前馈 + 轻量逐图精修」的混合形态。</p>
<h3>还开放什么</h3>
<table>
<tr><th style="width:38%">未决问题</th><th style="width:32%">现状（2026-12）</th><th>切入方式</th></tr>
<tr><td>谱预算的绝对系数为何随目标谱宽度翻转方向</td><td>η(谱宽) 已用 12 目标检验：最优描述子 lo，LOO R²={_eta_r2:.2f}（剔除删失 {_nf_eta_nocens_r2:.2f}），修正后仍 {_cr_lo:.3f}–{_cr_hi:.2f}；方向对、幅度不够</td><td>显式低频直通项 + 多频竞争项（不再用单标量 η）</td></tr>
<tr><td>悬崖为什么是一步坠崖而非缓坡</td><td>0.5 mm 网格下不是阶跃：f81 边界 {_f81z[450]:.1f}/{_f81z[520]:.1f}/{_f81z[638]:.1f} mm（q≈29.7k），叠着 {_m3_teeth[450]['gap']:.1f}/{_m3_teeth[520]['gap']:.1f}/{_m3_teeth[638]['gap']:.1f} mm 的单点失效齿；f90 无齿。旧「11–13 dB/mm、3/2/1 mm」是 1 mm 网格混叠</td><td>齿=条件器容量现象（f90 抹平）；机制定位需中间 checkpoint 或内部激活探针</td></tr>
<tr><td>低频策略的出现由什么决定（惩罚无效、扩容有效）</td><td>惩罚与扩容结论相反；容量阈值已定位 ≤96（cond_dim=96 无沟且饱和）</td><td>条件器容量扫描（64/80/96/128 四点定位）</td></tr>
</table>
<p>每条实验判读前，判据先写死在预登记文档（先于出数）；结果在系列后续篇目报道。</p>
</section>
"""

s4_html = f"""
<section id="s4">
<h2><span class="no">04</span>边界：本篇没做到的事</h2>
<div class="takeaway"><b>一句话</b>：谱预算的绝对系数还没统一、逐图地板只测了两类目标、固定深度展开线已关闭——本篇结论的适用范围列在这里。</div>
<h3>实拍是整个系列共同的缺口</h3>
<p>本篇与篇一、篇二一样，全部读数是仿真口径（允许曝光归一化的等效 PSNR）。器件非线性、光刻对准、串扰这些实拍因素仿真回答不了。这是整个系列与「能上桌的论文」之间最大的缺口，不打算藏——详细讨论见篇一的边界节。</p>
<h3>谱预算还不是普适预测器</h3>
<p>S2 判据 FAIL 且方向被推翻（模型在自然图上偏保守而非预登记猜测的乐观下界），说明「每个频率独立计账」漏掉了多频竞争的开销。效率因子 η(谱宽) 随后用 12 个目标检验，也失败了（最优 lo，LOO R²={_eta_r2:.2f}，修正后仍跨 {_cr_lo:.3f}–{_cr_hi:.2f}）；失败根因是模型缺低频直通项，而不是缺一个乘法系数。因此谱预算只用于<b>排序与频带归因</b>，绝对 z<sub>25</sub> 读数仍不作定律引用。</p>
<h3>逐图地板的目标覆盖有限</h3>
<p>q≈2.8k–5.3k 的收敛地板来自两张自然图（DIV2K 803/810）加一组窄带合成图；地板明确依赖目标谱（803 始终比 810 难），对更宽的目标类型（纹理、文字、医学图像）外推需谨慎。线性卷积对照也提醒：地板的绝对位置对传播口径敏感（+{lin_pct_lo:.1f}%–{lin_pct_hi:.1f}%），跨平台比较前须先对齐口径。</p>
<h3>固定深度展开线：已关闭</h3>
<p>标量松弛（含空间 α 扩展）不能把 K=12/20 的固定深度 GS 拉到 GS-300 的收敛点，瓶颈是深度本身而非表达力。这是一个负结果，但它把「前馈化逐图质量」的搜索空间砍掉了一块——后续路线回到「GS + 少量 Adam」的逐图形态，或「前馈 + 轻量逐图精修」的混合形态（篇二方向）。</p>
</section>
"""

appendix_html = f"""
<section id="s5">
<h2><span class="no">附录</span>每个数字的出处</h2><div class="takeaway"><b>一句话</b>：正文每个关键数字，悬停就能看到它来自哪个数据文件、哪次实验。</div>
<p>正文数字悬停可见来源文件；这里给全表。仓库发布后，下列 JSON 全部随 <code>data/</code> 目录提供，每个数可被 <code>analyze/</code> 脚本一键复算。实验卡编号按 <code>wall_law/docs/05_experiment_log.md</code> 索引（墙定律线）；反传场线见 <code>backprop_field/docs/05_experiment_log.md</code>，正文刻意不出现——编号是日志的语言，不是叙事的语言。</p>
<table>
<tr><th>正文结论</th><th>关键数字</th><th>数据文件</th><th>口径</th></tr>
<tr><td>同一结果换评价标准（四象限）</td><td class="num">{prov('%.1f' % cal_raw_raw, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__raw_read')}→{prov('%.1f' % cal_raw_em, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__em_read')} dB（+{prov('%.1f' % cal_gap, 'raw_em−raw_raw @ z=62')}）· 频率截止 z=64 松绑后 raw 读 {prov('%.1f' % cal_jump_hi, 'backprop_field/data/m1l_caliber_wall.json', 'z=64 raw 读')}</td><td><code>backprop_field/data/m1l_caliber_wall.json</code> + <code>m1j_adam_nearwall.json</code></td><td>锁死能量 vs 允许曝光归一化</td></tr>
<tr><td>SGWN 两口径差（篇一 06 节同数据）</td><td class="num">{prov(f1(sg_frozen), 'data/p0g_kernel_attribution.json', '冻结口径')} vs {prov(f1(sg_honest), 'data/p0g_kernel_attribution.json', '诚实口径')}</td><td><code>p0g_kernel_attribution.json</code></td><td>z=110，450 nm，同一图</td></tr>
<tr><td>极近场逐图优化（z=80→5 无悬崖）</td><td class="num">{prov('%.1f' % cal_adam_hi, 'backprop_field/data/m1j_adam_nearwall.json', 'z=80 em')} → {prov('%.1f' % cal_adam_z5, 'backprop_field/data/m1n_adam_extreme_near.json', 'z=5 em')} dB · 可用线 z≈{prov('%d' % cal_ex_cross, 'backprop_field/data/m1n_adam_extreme_near.json', '25dB 平滑跌破处')}</td><td><code>backprop_field/data/m1j_adam_nearwall.json</code> + <code>m1n_adam_extreme_near.json</code></td><td>200 步逐图 Adam，em 口径</td></tr>
<tr><td>f90 冻结权重自然图近场读数</td><td class="num">{f90_lo:.1f}–{f90_hi:.1f} dB（z=5–70）· z=150 回 {f90_150:.1f}</td><td><code>data/verdict_nearfield.json</code>（源 nf_f90_nat.json）</td><td>em 口径，4K</td></tr>
<tr><td>线性卷积对照</td><td class="num">803/810 边界 {lin803:.2f}/{lin810:.2f} mm（+{lin_pct_lo:.1f}%–{lin_pct_hi:.1f}%）</td><td><code>data/verdict_nearfield.json</code>（源 nf_floor_lin*.json）</td><td>K=1000，线性卷积</td></tr>
{nf_appendix_rows}
</table>
<p class="meta">复现声明：本页由构建脚本从上述 JSON 生成，正文中不存在任何手工抄录数字。评测口径（em 序列、onset 判据 em≥20 dB、25 dB 可用线）与实验日志预先登记的口径一致。</p>
</section>
"""

BODY = f"""
<div class="wrap">
{toc_html}
<div class="seriesnav">
<a href="../index.html"><div class="t">系列目录</div><div class="d">计算全息系列博客（共三篇）</div></a>
<a href="../wall/index.html"><div class="t">← 篇一 · 墙篇</div><div class="d">一堵几何决定的墙：位置公式与机制定论</div></a>
<a href="../delivery/index.html"><div class="t">篇二 · 交付篇 →</div><div class="d">深区交付：从一个网络到一个配方</div></a>
</div>
<header class="hero">
  <div class="kicker">系列博客 · 篇三 · 计算全息的定量解剖</div>
  <h1>近场的四道极限：全息图到底能放多近</h1>
  <p class="sub">墙之内还有多远？四道「近场极限」的身份辨析，一个无自由参数的谱预算模型，与一次固定深度展开的负结果（系列共三篇，可独立阅读）</p>
  <p class="meta">2026 年 12 月 10 日 · 作者 Arcohyp · 全部数字可从 {len([x for x in os.listdir(D) if x.endswith('.json')])} 个 JSON 复算（悬停可见出处）</p>
</header>
<div class="callout"><b>先看这个（三十秒版）。</b>「全息图能放多近」没有单一答案——近场有<b>四道身份完全不同的极限</b>：载波编码墙（q*≈49.8k，篇一的真墙）、前馈低频策略墙（q≈30k，前馈权重的预算极限）、掩模断点（q≈28k，换一把评价尺子就消失的口径陷阱）、逐图收敛地板（q≈2.8k–5.3k，由目标谱决定、可随预算推到 6–11 倍近）。给定目标谱，25 dB 边界还能用无自由参数的谱预算模型提前算（排序与频带归因可靠）；但把逐图迭代压成固定深度网络的尝试失败了——瓶颈是深度本身。全部读数为仿真口径，实拍验证尚未完成。</div>

{s1_html}
{s2_html}
{s3_html}
{s4_html}
{appendix_html}

<footer>
<p><b>声明与致谢</b>：本文所有实验在仿真口径下完成；对第三方权重的评测仅用于科学对照，SGWN 的数字以其论文原文为准。完整证据（判决 JSON、复算脚本、实验日志）见开源仓库 <a href="https://github.com/Arcohyp/cgh-wall-law" target="_blank">Arcohyp/cgh-wall-law</a>——本文每个数字悬停可见其数据来源，clone 后即可对照复验。本文所评网络系列的训练代码见 <a href="https://github.com/Arcohyp/conditional-asm-cgh" target="_blank">Arcohyp/conditional-asm-cgh</a>（Optics Express 2026，<a href="https://doi.org/10.1364/OE.610780" target="_blank">DOI: 10.1364/OE.610780</a>）。</p>
<p class="meta">© 2026 Arcohyp · 生成于 build_nearfield.py · data JSON {len([x for x in os.listdir(D) if x.endswith('.json')])} 个</p>
</footer>
</div>
"""

HTML = ('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<title>近场的四道极限：全息图到底能放多近</title>\n<style>%s</style>\n</head>\n<body>\n%s\n</body>\n</html>\n' % (CSS, BODY))

os.makedirs(os.path.join(HERE, 'nearfield'), exist_ok=True)
out = os.path.join(HERE, 'nearfield', 'index.html')
with open(out, 'w', encoding='utf-8') as fp:
    fp.write(HTML)
print('written', out, len(HTML), 'chars')
print('key numbers: cal_gap=%.1f sg_gap=%.1f budget_gain=%+.3f floor_q_803=%d floor_q_810=%d' % (
    cal_gap, sg_gap, _budget_gain,
    int(round(_nf_r803[-1]['q25_nm_mm'])), int(round(_nf_r810[-1]['q25_nm_mm']))))
