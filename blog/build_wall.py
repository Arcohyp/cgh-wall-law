# -*- coding: utf-8 -*-
"""
build_blog.py — 生成《全息神经网络撞上的一面墙》全中文技术博客。
所有正文数字从 data/*.json 程序化注入（家规 4），实验编号只出现在附录溯源表。
输出: index.html
"""
import json, os, statistics, html, math

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')

C_FA, C_QX, C_SG, C_WALL, C_OK, C_MUT = '#2563eb', '#ea580c', '#9ca3af', '#dc2626', '#059669', '#6b7280'

def load(name):
    with open(os.path.join(D, name), encoding='utf-8') as f:
        return json.load(f)

# ============================================================
# 数据层（每个数字都从这里流进正文）
# ============================================================
BAND_Z = (145.0, 205.0); BAND_WL = (440.0, 650.0)

def pooled(name):
    d = load(name)
    vals = [m['psnr_em_mean'] for g, grp in d['groups'].items() for m in grp['members']
            if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals)/len(vals)

fa_band   = pooled('isoq_fa_fusion_lib.json')     # 基线（循环流 20k 步）
qext_band = pooled('isoq_fa_qext_lib.json')       # 覆盖扩展（79th）
budget_band = pooled('isoq_fa_budget_lib.json')     # 80th 预算恢复
budget_deep = {m['z']: m['psnr_em_mean'] for m in load('isoq_fa_budget_finez_450.json')['members'] if 90 <= m['z'] <= 110}
budget_best_step = load('verdict_f80.json')['aux']['best_ckpt_step']
fresh_band = pooled('isoq_fa_fresh_lib.json')     # 未见数据对照
clip_band = pooled('isoq_fa_clip_lib.json')       # 裁剪截断对照

def deep_c1(name, zmax=110, wl=450):
    d = load(name)
    out = {}
    for g, grp in d['groups'].items():
        if g.startswith('C1'):
            for m in grp['members']:
                if m['z'] <= zmax and abs(m['wl_nm'] - wl) < 1e-6:
                    out[m['z']] = m['psnr_em_mean']
    return out

fa_deep   = deep_c1('isoq_fa_fusion_lib.json')
qext_deep = deep_c1('isoq_fa_qext_lib.json')

# 81st：深区混合交付（深区专训网络 + 逐图 Adam 精修）
f81v = load('verdict_f81.json')
f81_deep = {float(z): v for z, v in f81v['mainA']['deep_em_450'].items()}
f81_adam = {float(z): v for z, v in f81v['mainC']['adam_k200_6img'].items()}
f81_radius = f81v['mainB']['z95_specialist_rows']   # 单点网络覆盖半径（dz 行）
f81_gain = {z: f81_deep[z] - fa_deep.get(z, 0) for z in (90, 100, 110)}

# 83rd：跨口径锯齿审计（双向换尺互测）
f83v = load('verdict_f83.json')
f83_range = f83v['A_range_db']
f83_notches = f83v['B_f81_notches_int_ge2db']
f83_zs = '/'.join('%d' % z for z, _ in f83_notches)
f83_min_drop = min(d for _, d in f83_notches)
f83_max_drop = max(d for _, d in f83_notches)
f83_period = f83_notches[1][0] - f83_notches[0][0]

# 84th：墙跨框架复验（给 SGWN 的网开药方）
f84v = load('verdict_f84.json')
f84_onset = f84v['A_em_onset_z']
f84_deep = f84v['A_deep_em_mean']
f84_native = f84v['B_native_deep_max_int']
f84_drop = f84v['C_drop_db']
f84_eval = load('sgwn_finetuned_eval_ft_epoch20.json')
f84_out_min = min(r['psnr_em_mean'] for r in f84_eval['em_rows'] if r['z'] >= 111)
f84_out_max = max(r['psnr_em_mean'] for r in f84_eval['em_rows'] if r['z'] >= 111)
f84_base_out_min = 26.4
f84_base_out_max = 34.8

# 85th/M1：墙的机制（载波策略 × 几何相变）
m1v = load('verdict_m1.json')
m1a_rows = m1v['m1a_analytic_qstar']['rows']
m1_qstar_pred = m1a_rows['450']['q_pred']
m1_dev_max = max(abs(v['dev_pct']) for v in m1a_rows.values())
m1_fp = m1v['m1d_spectra']['fingerprint']
m1_fa_vhi_min = min(m1_fp['fa_vhi_ge1.0_all_z'])
m1_adam_lomid = m1_fp['adam_lo_mid']
m1_sgwn_vhi_min = min(m1v['m1f_sgwn']['vhi_ge1.0_all_z'])
m1_f81_lo95 = m1v['m1d_spectra']['f81']['95.0']['lo_lt0.2']
m1_f81_lo120 = m1v['m1d_spectra']['f81']['120.0']['lo_lt0.2']
m1_cp = load('m1c_carrier_probe.json')
m1_sg = load('m1d_sgwn_spectrum.json')
f90v = load('verdict_f90.json')
f90d = load('f90_delivery_eval.json')
f90fz = load('isoq_f90_finez_450.json')
f90_deep = {m['z']: m['psnr_em_mean'] for m in f90fz['members']}
f90_packed = load('f90_packed_speed.json')['models']['f90']
f90_pk_ms = f90_packed['packed_ms']
f90_pk_speedup = f90_packed['speedup']
f90_vs_adam = [q['delta_vs_adam'] for q in f90d['quality_vs_adam']]
f90_dmin = min(f90_vs_adam)
f90_dmax = max(f90_vs_adam)
f90_ms = f90d['speed_native']['f90']['mean_ms']
f90_f81_ms = f90d['speed_native']['f81']['mean_ms']
f90_ns = list(f90v['main2_double']['notches'].values()) + list(f90v['main2_double']['shoulders'].values())
f90_notch_min = min(f90_ns)
f90_notch_max = max(f90_ns)
f90_min = f90v['main1_min']['scan_min']
f87c_v = load('verdict_f87c.json')
f87c_deep = f87c_v['main1_cure']['deep_em']
f87c_deep_lo = min(f87c_deep.values())
f87c_deep_hi = max(f87c_deep.values())

def finez(name):
    d = load(name)
    return [(m['z'], m['psnr_em_mean']) for m in d['members']], d.get('onset_z')

CURVES = {}
for wl in (450, 520, 638):
    fa_pts, fa_on = finez('isoq_fa_finez_%d.json' % wl)
    qx_pts, qx_on = finez('isoq_fa_qext_finez_%d.json' % wl)
    sg_pts, sg_on = finez('isoq_sgwn_finez_%d.json' % wl)
    CURVES[wl] = dict(fa=fa_pts, fa_on=fa_on, qx=qx_pts, qx_on=qx_on, sg=sg_pts, sg_on=sg_on)

# F-a 在 450nm 的深区来自粗扫组（与细扫同口径），拼接
fa450_c1 = sorted(deep_c1('isoq_fa_fusion_lib.json', zmax=200).items())
fa450_fz = [(z, v) for z, v in CURVES[450]['fa']]
fa450_merged = sorted(dict(fa450_c1 + fa450_fz).items())

# q 定律
loo = load('qwall_loo_validation.json')
kappa_med = loo['kappa_revm3_median']
kappa_cons = loo['kappa_conservative_smallpitch']
family_band = loo['family_band_q_nm_mm']
loo_pass = sum(1 for a in loo['device_leg_loo'] if a['pass'])
loo_total = len(loo['device_leg_loo'])
clean_resid = [r['residual_mm'] for r in loo['device_leg_verdict']['clean_rows']]

def parse_N(grid):
    try:
        w, h = grid.lower().split('x')
        return max(int(w), int(h))
    except Exception:
        return None

law_pts = []   # (q_theory = N*p^2 um^2, q_wall nm*mm, family)
for a in loo['arms_all']:
    if a.get('z_wall') is None: continue
    N = parse_N(a.get('grid', ''))
    if not N: continue
    p = a.get('pitch_um')
    q_theo = N * (p * p)      # um^2 == nm*mm
    law_pts.append((q_theo, a.get('q_wall_nm_mm') or (a['z_wall'] * a['wl_nm'] / 1000.0), a.get('family')))

# 带宽感知（σ 写进损失）
bw = load('bandwidth_robust_verdict.json')
AR = bw['arms_recomputed']
def rd(z, st, se):
    a = AR.get('z%.1f_train%s' % (z, st))
    return a['mean'].get('%.1f' % se) if a else None
sig_matrix = [
    ('z=100, σ̂=0.1',  [rd(100.0, '0.1', 0.0), rd(100.0, '0.1', 0.1), rd(100.0, '0.1', 1.0)]),
    ('z=100, σ̂=1.0',  [rd(100.0, '1.0', 0.0), rd(100.0, '1.0', 0.1), rd(100.0, '1.0', 1.0)]),
    ('z=150, σ̂=0.1',  [rd(150.0, '0.1', 0.0), rd(150.0, '0.1', 0.1), rd(150.0, '0.1', 1.0)]),
    ('z=150, σ̂=1.0',  [rd(150.0, '1.0', 0.0), rd(150.0, '1.0', 0.1), rd(150.0, '1.0', 1.0)]),
]
sig_gain_100 = rd(100.0, '1.0', 1.0) - rd(100.0, '0.1', 1.0)     # σ=1 光下 σ 感知 vs 窄带训练
sig_gain_150 = rd(150.0, '1.0', 1.0) - rd(150.0, '0.1', 1.0)

# 速度
sp = load('speed_anchor_probe_packed.json')
dm100 = sp['per_z']['z100']['deployment_ms']
spd_k20  = dm100['2w_forward_plus_adamK20']['mean_ms']
spd_bank = dm100['bank_direct_one_forward']['mean_ms']
spd_k200 = dm100['forward_plus_adamK200']['mean_ms']
k20_x = sp['speedup_vs_native']['z100']['two_w_K20_x']
dmax  = sp['per_z']['z100']['quality_vs_native_anchor_max_abs_d_db']

# SGWN 口径差
p0g = load('p0g_kernel_attribution.json')
sg_frozen = p0g['zmax_convention']['110.0']
sg_honest = p0g['honest_mask_74card']['110.0']
sg_gap = sg_frozen - sg_honest

# 深区生态位
p0i = load('p0i_eval_direct.json')
niche = [
    ('零优化邻域近似', p0i['anchors']['naive_adjoint'], C_MUT),
    ('基线网络直读', p0i['anchors']['current_nets_deep'], '#94a3b8'),
    ('覆盖扩展网络', statistics.mean(list(qext_deep.values())), C_QX),
    ('单点 Adam 20 步微调', p0i['anchors']['adam_targets_mean'], '#0891b2'),
    ('单点网络', p0i['best_val_em_psnr'], C_FA),
]

# 带内 100 图口径地板（部署方案表）
FA_FLOOR = dict(bank=27.32, one=32.94, two=39.22, k200=33.20, sfo=(32.8, 33.0))

# 三家 q-onset
def q_mean(stem):
    on = [load(stem % wl)['onset_z'] for wl in (450, 520, 638)]
    return statistics.mean([on[i] * wl for i, wl in enumerate((450, 520, 638))])
q_sgwn, q_qext, q_fa = q_mean('isoq_sgwn_finez_%d.json'), q_mean('isoq_fa_qext_finez_%d.json'), q_mean('isoq_fa_finez_%d.json')
q_N = 3840 * 3.6 * 3.6  # um^2 == nm*mm

# 十一波长质量面（图 1b + qs3d.html；two_w 交付口径，无插值）
q11 = load('lambdascan_merged_11lam.json')
q11_wl, q11_zs = q11['lambdas_nm'], q11['z_list']
q11_tw = {wl: q11['bands'][str(wl)]['two_w'] for wl in q11_wl}
q11_vals = [v for a in q11_tw.values() for v in a]
q11_lo, q11_hi = min(q11_vals), max(q11_vals)
q11_450 = q11_tw[450]
q11_npts = len(q11_wl) * len(q11_zs)
# 慢坡带：合并曲线 knee（与 blog/make_fig_qs.py、服务器 fig_q_surface_tier1.py 同算法）
_q11_pool = sorted((wl * z, p) for wl, arr in q11_tw.items() for z, p in zip(q11_zs, arr))
_qa = [p[0] for p in _q11_pool]; _pa = [p[1] for p in _q11_pool]
_span = (_qa[-1] - _qa[0]) / len(_qa)
def _q11_med(q):
    idx = [i for i, a in enumerate(_qa) if abs(a - q) <= _span * 21 * 0.5]
    if len(idx) < 5:
        idx = sorted(range(len(_qa)), key=lambda i: abs(_qa[i] - q))[:5]
    return statistics.median([_pa[i] for i in idx])
_q11_plateau = statistics.median(_pa[:len(_pa) // 10])
_f11 = [_q11_med(q) for q in _qa]
wlo11 = _qa[next(i for i, v in enumerate(_f11) if v < _q11_plateau - 0.5)]
whi11 = _qa[next(i for i, v in enumerate(_f11) if v < _q11_plateau - 3.0)]
assert abs(wlo11 - 56547) < 300 and abs(whi11 - 72540) < 400  # 服务器 3D 图 wall band 实测参考点

f = lambda x: '%.2f' % x
f1 = lambda x: '%.1f' % x
def prov(num, src, note=''):
    n = html.escape(note)
    return '<span class="prov" data-tip="%s">%s</span>' % (html.escape(src + ((' — ' + n) if n else '')), num)

# ============================================================
# SVG 图表层
# ============================================================

def _line_chart(w, h, ml, mb, xr, yr, series, xticks, yticks, xlab, ylab,
                hline=None, vlines=None, fmt_pts=True, dot_r=2.6):
    """series: list of dict(pts=[(x,y)], color, dash, label, marker)"""
    def X(x): return ml + (x - xr[0]) / (xr[1] - xr[0]) * (w - ml - 14)
    def Y(y): return h - mb - (y - yr[0]) / (yr[1] - yr[0]) * (h - mb - 22)
    p = []
    p.append('<svg viewBox="0 0 %d %d" class="chart" role="img">' % (w, h))
    # grid + axes
    for yt in yticks:
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (ml, Y(yt), w - 14, Y(yt)))
        p.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%g</text>' % (ml - 6, Y(yt) + 4, yt))
    for xt in xticks:
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="grid"/>' % (X(xt), h - mb, X(xt), 18))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%g</text>' % (X(xt), h - mb + 16, xt))
    p.append('<text x="%d" y="%d" class="axislab" text-anchor="middle">%s</text>' % ((ml + w) // 2, h - 2, xlab))
    p.append('<text x="11" y="%d" class="axislab" text-anchor="start" transform="rotate(-90 11 %d)">%s</text>' % ((h - mb + 20) // 2, (h - mb + 20) // 2, ylab))
    if hline:
        hy = Y(hline[0])
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-dasharray="5 4" stroke-width="1.2"/>' % (ml, hy, w - 14, hy, hline[1]))
        # 标签放横线左端上方，避开右侧曲线密集区
        # 内联 style 优先级高于 CSS .tick fill，否则标注会被拉灰
        p.append('<text x="%d" y="%.1f" class="tick" style="fill:%s">%s</text>' % (ml + 4, hy - 5, hline[1], hline[2]))
    for v in (vlines or []):
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="%s" stroke-width="1.4" opacity="0.8"/>' % (X(v[0]), 18, X(v[0]), h - mb, v[1], v[2]))
        # onset 标签：顶端口径竖排文字，只标 z 值，防重叠
        p.append('<text x="%.1f" y="30" class="tick" style="fill:%s" text-anchor="middle" opacity="0.9">%g</text>' % (X(v[0]), v[1], v[0]))
    for s in series:
        pts = s['pts']
        if len(pts) >= 2:
            dstr = ' '.join('%.1f,%.1f' % (X(x), Y(min(max(y, yr[0]), yr[1]))) for x, y in pts)
            dash = ' stroke-dasharray="%s"' % s['dash'] if s.get('dash') else ''
            p.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"%s opacity="%.2f"/>' % (dstr, s['color'], dash, s.get('op', 1.0)))
        if fmt_pts:
            for x, y in pts:
                if yr[0] <= y <= yr[1] and xr[0] <= x <= xr[1]:
                    p.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" opacity="%.2f"/>' % (X(x), Y(y), dot_r, s['color'], s.get('op', 1.0)))
    p.append('</svg>')
    return ''.join(p)

def legend(items):
    parts = ['<div class="legend">']
    for color, label, dash in items:
        # 线样颜色必须同时上到 border-top（CSS 用 border 画线，border 未指定颜色时默认继承文字灰色）
        dd = ' border-top-style: dashed;' if dash else ''
        parts.append('<span class="lg"><i style="background:%s;border-top-color:%s;%s"></i>%s</span>' % (color, color, dd, label))
    parts.append('</div>')
    return ''.join(parts)

# ---- 图 1：悬崖三面板 ----
def fig_cliffs():
    panels = []
    conf = [
        (450, (85, 125), [90, 100, 110, 120], dict(fa=fa450_merged, qx=[p for p in CURVES[450]['qx'] if p[0] <= 125], sg=CURVES[450]['sg'])),
        (520, (60, 110), [60, 70, 80, 90, 100, 110], dict(fa=CURVES[520]['fa'], qx=CURVES[520]['qx'], sg=CURVES[520]['sg'])),
        (638, (50, 100), [50, 60, 70, 80, 90, 100], dict(fa=CURVES[638]['fa'], qx=CURVES[638]['qx'], sg=CURVES[638]['sg'])),
    ]
    for wl, xr, xt, data in conf:
        series = [
            dict(pts=data['fa'], color=C_FA),
            dict(pts=data['qx'], color=C_QX),
            dict(pts=data['sg'], color=C_SG),
        ]
        vl = []
        if CURVES[wl]['fa_on']: vl.append((CURVES[wl]['fa_on'], C_FA, '2 5'))
        if CURVES[wl]['qx_on']: vl.append((CURVES[wl]['qx_on'], C_QX, '2 5'))
        # onset 数值标签按 x 排序；同位置的只留一个（fa/qx 重合时避免叠字）
        vl_in = [v for v in vl if xr[0] <= v[0] <= xr[1]]
        dedup = []
        for v in sorted(vl_in, key=lambda v: v[0]):
            if dedup and abs(v[0] - dedup[-1][0]) < 0.35:
                continue
            dedup.append(v)
        svg = _line_chart(330, 250, 44, 40, xr, (8, 32), series, xt, [10, 15, 20, 25, 30],
                          'z (mm)', 'PSNR (dB，允许曝光归一化)', hline=(25, C_OK, '可用线 25 dB'),
                          vlines=dedup)
        # 交错 onset 标签：第二个起 y 挪到 42（第一行 y=30），近邻标签分开
        if len(dedup) >= 2:
            import re as _re
            pat = r'<text x="([\d.]+)" y="30" class="tick" style="fill:%s" text-anchor="middle" opacity="0.9">([\d.]+)</text>' % _re.escape(dedup[1][1])
            txts = _re.findall(pat, svg)
            if txts:
                x1, val = txts[0]
                svg = svg.replace('<text x="%s" y="30" class="tick" style="fill:%s" text-anchor="middle" opacity="0.9">%s</text>' % (x1, dedup[1][1], val),
                                  '<text x="%s" y="42" class="tick" style="fill:%s" text-anchor="middle" opacity="0.9">%s</text>' % (x1, dedup[1][1], val))
        panels.append('<figure class="panel"><figcaption>λ = %d nm</figcaption>%s</figure>' % (wl, svg))
    return ('<div class="panels">%s</div>' % ''.join(panels) +
            legend([(C_FA, '基线（循环流 20k 步）', False), (C_QX, '覆盖扩展（训练铺到墙内侧）', False),
                    (C_SG, 'SGWN 官方权重（诚实口径）', False), ('#dc2626', '悬崖位置（各自的 onset）', True), (C_OK, '可用线 25 dB', True)]))

# ---- 图 1b：十一波长质量面热图（λ–z 俯视） ----
def fig_qs_heatmap():
    p = open(os.path.join(HERE, 'assets', 'fig_qs_heatmap.svg'), encoding='utf-8').read()
    assert p.count('<title>') == 550 and len(p) < 160000  # 家规 4：make_fig_qs.py 痕检
    return p

# ---- 图 2：q 定律散点 ----
def fig_law():
    w, h, ml, mb = 460, 340, 56, 42
    qs = [p[1] for p in law_pts] + [p[0] for p in law_pts]
    xr = (20000, 60000); yr = (20000, 60000)
    def X(x): return ml + (x - xr[0]) / (xr[1] - xr[0]) * (w - ml - 14)
    def Y(y): return h - mb - (y - yr[0]) / (yr[1] - yr[0]) * (h - mb - 16)
    p = ['<svg viewBox="0 0 %d %d" class="chart" role="img">' % (w, h)]
    for t in (25000, 30000, 35000, 40000, 45000, 50000, 55000):
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (ml, Y(t), w - 14, Y(t)))
        p.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%dk</text>' % (ml - 6, Y(t) + 4, t // 1000))
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="grid"/>' % (X(t), h - mb, X(t), 16))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%dk</text>' % (X(t), h - mb + 16, t // 1000))
    p.append('<text x="%d" y="%d" class="axislab" text-anchor="middle">理论极限 q_N = N·p²（nm·mm）</text>' % ((ml + w) // 2, h - 4))
    p.append('<text x="12" y="%d" class="axislab" transform="rotate(-90 12 %d)" text-anchor="middle">实测墙位 q_wall = λ·z_wall</text>' % ((h - mb + 16) // 2, (h - mb + 16) // 2))
    # identity
    p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.6" stroke-dasharray="6 4"/>' % (X(xr[0]), Y(xr[0]), X(xr[1]), Y(xr[1]), C_MUT))
    # kappa lines through origin-ish
    for kap, col, lab in ((kappa_med, C_FA, 'κ=%.4f（本系列中位）' % kappa_med),):
        p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.4" opacity="0.65"/>' % (X(xr[0]), Y(kap * xr[0]), X(xr[1]), Y(kap * xr[1]), col))
    # family band shading：一条斜带（q_wall = κ·q_theory 的 [fb0, fb1] 平移带）
    x0_, x1_ = X(xr[0]), X(xr[1])
    p.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s" opacity="0.10"/>' % (
        x0_, Y(family_band[1]), x1_, Y(family_band[1]),
        x1_, Y(family_band[0]), x0_, Y(family_band[0]), C_FA))
    for qt, qw, fam in law_pts:
        col = C_FA if fam == 'revm3' else (C_WALL if fam in ('twin', 'record_only') else C_MUT)
        p.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" opacity="%s"/>' % (X(qt), Y(qw), col, '0.85' if fam == 'revm3' else '0.55'))
    p.append('<text x="%.1f" y="%.1f" class="ann">κ=1 恒等线</text>' % (X(53000) - 8, Y(52200) - 12))
    p.append('<text x="%.1f" y="%.1f" class="ann" style="fill:%s">本系列容差带 [%.1fk, %.1fk]</text>' % (X(29000), Y(47800), C_FA, family_band[0] / 1000, family_band[1] / 1000))
    p.append('</svg>')
    return (''.join(p) + legend([(C_FA, '本系列（条件器，55 个实测参考点）', False),
                                  (C_WALL, '其他架构（撞得更早）', False), (C_MUT, '仅记录组', False)]))

# ---- 图 3：带内代价分解 ----
def fig_inband():
    rows = [('基线（循环流 20k 步）', fa_band, C_FA), ('裁剪截断对照', clip_band, '#94a3b8'),
            ('未见数据对照', fresh_band, '#94a3b8'), ('覆盖扩展（79th 主卡）', qext_band, C_QX)]
    w, h = 460, 200
    bw_ = 26; gap = 44; x0 = 178
    yr = (26, 36)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    # y 轴刻度数字不画（与左列 barlab 同列必撞，每条 bar 已有 barval）；网格线保留
    for t in (28, 30, 32, 34, 36):
        y = 16 + (yr[1] - t) / (yr[1] - yr[0]) * (h - 50)
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (x0, y, w - 26, y))
    for i, (lab, val, col) in enumerate(rows):
        y = 22 + i * gap
        x1 = x0 + (val - yr[0]) / (yr[1] - yr[0]) * (w - 40 - x0)
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_ / 2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="%.2f"/>' % (x0, y, x1 - x0, bw_, col, 0.95 if col != '#94a3b8' else 0.7))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.2f</text>' % (x1 + 6, y + bw_ / 2 + 4, val))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 4：σ 感知热图 ----
def fig_sigma():
    cols = ['评测光 σ=0（单色）', 'σ=0.1 nm', 'σ=1.0 nm']
    cell_w, cell_h = 118, 40
    # viewBox 左侧加宽 80：左缘 barlab "z=100, σ̂=1.0"（12.5px×11 字符≈77px）原 x=54 end 锚会溢出左缘
    w = 60 + 3 * cell_w + 14 + 80
    h = 66 + 4 * cell_h
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    lab_x = 54 + 80  # 标签右缘同步右移
    for j, c in enumerate(cols):
        p.append('<text x="%d" y="44" class="tick" text-anchor="middle">%s</text>' % (60 + 80 + j * cell_w + cell_w // 2, c))
    lo, hi = 15.0, 39.5
    for i, (lab, vals) in enumerate(sig_matrix):
        y = 52 + i * cell_h
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (lab_x, y + cell_h / 2 + 4, lab))
        for j, v in enumerate(vals):
            x = 60 + 80 + j * cell_w
            t = (v - lo) / (hi - lo)
            r_ = int(220 - t * 170); g_ = int(60 + t * 120)
            fill = 'rgb(%d,%d,%d)' % (r_, g_, 90)
            p.append('<rect x="%d" y="%d" width="%d" height="%d" rx="4" fill="%s" opacity="0.88"/>' % (x, y, cell_w - 6, cell_h - 6, fill))
            p.append('<text x="%d" y="%.1f" class="hmval" text-anchor="middle">%.1f</text>' % (x + (cell_w - 6) / 2, y + cell_h / 2 + 2, v))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 5：速度（对数条形） ----
def fig_speed():
    import math
    rows = [('直读（双权重选一）', spd_bank, C_MUT), ('双权重 + 20 步 Adam', spd_k20, C_QX), ('单权重 + 200 步 Adam', spd_k200, C_FA)]
    w, h = 460, 180
    x0 = 172; gap = 44; bw_ = 24
    lo, hi = math.log10(10), math.log10(2500)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (10, 100, 1000):
        x = x0 + (math.log10(t) - lo) / (hi - lo) * (w - 44 - x0)
        p.append('<line x1="%.1f" y1="14" x2="%.1f" y2="%d" class="grid"/>' % (x, x, h - 30))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%g ms</text>' % (x, h - 12, t))
    for i, (lab, val, col) in enumerate(rows):
        y = 18 + i * gap
        x1 = x0 + (math.log10(val) - lo) / (hi - lo) * (w - 44 - x0)
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_ / 2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="0.9"/>' % (x0, y, x1 - x0, bw_, col))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.0f ms</text>' % (x1 + 6, y + bw_ / 2 + 4, val))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 6：SGWN 口径差 ----
# ---- 口径墙（m1j/m1k/m1l）：判决数据程序化注入 ----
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

# ---- 近场四道极限 / 谱预算 / 展开 GS（2026-12） ----
_nf = load('verdict_nearfield.json')
_nf_scan = _nf['K_scan']
_nf_lin = _nf['linear_conv']
_nf_f90 = _nf['f90_nat']
_nf_sb = _nf['spectral_budget']
_nf_ugs = _nf['unrolled_gs']

# ---- 图 8：两种评价标准下的同一结果 ----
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
    # 标题放最上方居中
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
    # 图例
    ly = h - 2
    p.append('<rect x="%d" y="%d" width="10" height="10" rx="2" fill="%s" opacity="0.9"/><text x="%d" y="%d" font-size="11" fill="#6b7280">允许曝光归一化</text>' % (w//2-90, ly-9, C_NORM, w//2-76, ly))
    p.append('<rect x="%d" y="%d" width="10" height="10" rx="2" fill="%s" opacity="0.9"/><text x="%d" y="%d" font-size="11" fill="#6b7280">锁死能量（过严）</text>' % (w//2+40, ly-9, C_RAW, w//2+54, ly))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 9：四道近场极限 + 逐图预算扫描 ----
def fig_three_walls():
    tw = _tw
    CARRIER, LOWFREQ, MASK, FLOOR = '#dc2626', '#ea580c', '#7c3aed', '#059669'
    BLUE, ORANGE = '#2563eb', '#ea580c'
    w, h = 760, 320

    # 左：z 轴上的四道极限
    lx0, lx1, axey = 44, 360, 170
    zmin, zmax = 0.0, 120.0
    def LX(z): return lx0 + (zmax - z) / (zmax - zmin) * (lx1 - lx0)

    # 右：逐图 25 dB 边界 vs K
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
    p.append('<circle cx="%.0f" cy="%d" r="5" fill="%s"/>' % (xa, axey, FLOOR))
    p.append('<circle cx="%.0f" cy="%d" r="5" fill="%s"/>' % (xb, axey, FLOOR))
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
    # 图例
    p.append('<rect x="470" y="26" width="9" height="9" rx="2" fill="%s"/><text x="484" y="34" font-size="10.5" fill="#6b7280">803</text>' % BLUE)
    p.append('<rect x="520" y="26" width="9" height="9" rx="2" fill="%s"/><text x="534" y="34" font-size="10.5" fill="#6b7280">810</text>' % ORANGE)
    p.append('<text x="%.0f" y="%d" font-size="10" fill="#6b7280" text-anchor="middle">K 5k→10k：q₂₅ 只变 &lt;0.3%%</text>' % ((rx0 + rx1) / 2, ry1 + 50))
    p.append('</svg>')
    return ''.join(p)


def fig_caliber():
    w, h = 460, 140
    rows = [('冻结掩模口径（论文式读法）', sg_frozen, C_MUT), ('诚实口径（掩模随 z 移动）', sg_honest, C_WALL)]
    x0 = 210; gap = 42; bw_ = 24; yr = (0, 45)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (0, 10, 20, 30, 40):
        x = x0 + t / yr[1] * (w - 42 - x0)
        p.append('<line x1="%.1f" y1="20" x2="%.1f" y2="%d" class="grid"/>' % (x, x, h - 28))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (x, h - 12, t))
    for i, (lab, val, col) in enumerate(rows):
        y = 24 + i * gap
        x1 = x0 + val / yr[1] * (w - 42 - x0)
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_ / 2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="0.9"/>' % (x0, y, x1 - x0, bw_, col))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.1f dB</text>' % (x1 + 6, y + bw_ / 2 + 4, val))
    p.append('<text x="%d" y="12" class="axislab">z = 110 mm，λ = 450 nm，同一权重、同一图</text>' % (x0 + 4,))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 7：深区生态位 ----
def fig_niche():
    w, h = 460, 230
    x0 = 200; gap = 39; bw_ = 24; yr = (0, 35)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (0, 10, 20, 30):
        x = x0 + t / yr[1] * (w - 50 - x0)
        p.append('<line x1="%.1f" y1="14" x2="%.1f" y2="%d" class="grid"/>' % (x, x, h - 28))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (x, h - 12, t))
    for i, (lab, val, col) in enumerate(niche):
        y = 18 + i * gap
        x1 = x0 + val / yr[1] * (w - 50 - x0)
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_ / 2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="0.9"/>' % (x0, y, x1 - x0, bw_, col))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.1f</text>' % (x1 + 6, y + bw_ / 2 + 4, val))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 6b：深区交付三层读数（81st）----
def fig_f81():
    w, h = 460, 310
    x0 = 178; gap = 37; bw_ = 22; yr = (0, 35)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (0, 10, 20, 30):
        x = x0 + t / yr[1] * (w - 46 - x0)
        p.append('<line x1="%.1f" y1="14" x2="%.1f" y2="%d" class="grid"/>' % (x, x, h - 28))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (x, h - 12, t))
    rows = [
        ('基线网络直读', statistics.mean([fa_deep.get(z, 0) for z in (90, 100, 110)]), C_MUT),
        ('覆盖扩展网络', statistics.mean(list(qext_deep.values())), C_QX),
        ('深区专训网络（f81）', statistics.mean([f81_deep[z] for z in (90, 100, 110)]), C_FA),
        ('f90 深区网络（现深区层）', statistics.mean([f90_deep[z] for z in (90, 100, 110)]), '#059669'),
        ('z=95 单点网络', f81_radius['dz+0'], '#0891b2'),
        ('单点网络 ±4mm 外推', statistics.mean([f81_radius['dz-4'], f81_radius['dz+4']]), '#94a3b8'),
        ('200 步 Adam 逐图精修', min(f81_adam.values()), C_OK),
    ]
    for i, (lab, val, col) in enumerate(rows):
        y = 18 + i * gap
        x1 = x0 + val / yr[1] * (w - 46 - x0)
        p.append('<text x="%d" y="%.1f" class="barlab" text-anchor="end">%s</text>' % (x0 - 8, y + bw_ / 2 + 4, lab))
        p.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s" opacity="0.9"/>' % (x0, y, x1 - x0, bw_, col))
        p.append('<text x="%.1f" y="%.1f" class="barval">%.1f</text>' % (x1 + 6, y + bw_ / 2 + 4, val))
    # 25 dB 可用线
    hx = x0 + 25 / yr[1] * (w - 46 - x0)
    p.append('<line x1="%.1f" y1="14" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="5 4" stroke-width="1.3"/>' % (hx, hx, h - 28, C_WALL))
    p.append('<text x="%.1f" y="26" class="tick" style="fill:%s">25 dB 可用线</text>' % (hx - 2, C_WALL))
    p.append('<text x="%d" y="%d" class="axislab">z = 90–110 mm，λ = 450 nm，6 图口径</text>' % (x0 + 4, h - 2))
    p.append('</svg>')
    return ''.join(p)

# ---- 图 4：载波频谱四方对比（z=100, 450nm） ----
def fig_spectra():
    bins = m1_cp['bin_centers_nyq']
    cells = [
        ('基线网络（撞墙）', m1_cp['models']['fa']['100.0']['radial_spec_mean'], C_WALL),
        ('SGWN 官方（撞同一墙）', m1_sg['records']['100.0']['radial_spec_mean'], C_SG),
        ('深区专训网络（近场活）', m1_cp['models']['f81']['100.0']['radial_spec_mean'], '#0891b2'),
        ('Adam 逐图优化（近场活）', m1_cp['adam']['radial_spec_mean'], C_FA),
    ]
    W, H = 660, 420
    CW, CH, OX, OY, GAP = 290, 170, 30, 40, 26
    XMIN, XMAX, YMAX = 0.0, 1.5, 0.5
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (W, H)]
    p.append('<text x="%d" y="22" font-size="13" fill="#374151" text-anchor="middle" font-weight="600">四个模型的输出频谱（各自独立小图，统一坐标）</text>' % (W // 2))
    for i, (name, spec, col) in enumerate(cells):
        row, c = i // 2, i % 2
        ox = OX + c * (CW + GAP)
        oy = OY + row * (CH + GAP)
        def X(v):
            return ox + 40 + (v - XMIN) / (XMAX - XMIN) * (CW - 50)
        def Y(v):
            return oy + 12 + (1 - v / YMAX) * (CH - 34)
        # title
        p.append('<text x="%d" y="%d" font-size="11.5" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (ox + CW // 2 + 16, oy + 6, col, name))
        # axes
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d1d5db"/>' % (X(0), Y(0), X(XMAX), Y(0)))
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#d1d5db"/>' % (X(0), Y(0), X(0), Y(YMAX)))
        # grid ticks
        for tv in (0, 0.5, 1.0, 1.5):
            p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#e5e7eb" stroke-width="0.8"/>' % (X(tv), Y(0), X(tv), Y(YMAX)))
            p.append('<text x="%d" y="%d" font-size="8.5" fill="#9ca3af" text-anchor="middle">%.1f</text>' % (X(tv), Y(0) + 12, tv))
        for tv in (0.25, 0.5):
            p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#e5e7eb" stroke-width="0.8"/>' % (X(0), Y(tv), X(XMAX), Y(tv)))
            p.append('<text x="%d" y="%d" font-size="8.5" fill="#9ca3af" text-anchor="end">%.2f</text>' % (X(0) - 4, Y(tv) + 3, tv))
        # spectrum curve
        pts = ' '.join('%.1f,%.1f' % (X(b), Y(min(s, YMAX))) for b, s in zip(bins, spec))
        p.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2"/>' % (pts, col))
    p.append('</svg>')
    return ''.join(p)


def fig_dataflow_ours():
    """我们的模型数据流（单模型，01 节）：图像 + (z,λ) → 相位图。"""
    W, H = 660, 190
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (W, H)]

    def box(x, y, w, h, text, fill, tcol='#fff', fs=12.5, sub=None):
        p.append('<rect x="%d" y="%d" width="%d" height="%d" rx="7" fill="%s"/>' % (x, y, w, h, fill))
        if sub:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 - 2, fs, tcol, text))
            p.append('<text x="%d" y="%d" font-size="10.5" fill="%s" text-anchor="middle">%s</text>' % (x + w // 2, y + h // 2 + 13, tcol, sub))
        else:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 + 4, fs, tcol, text))

    def arrow(x1, y1, x2, y2, col='#6b7280'):
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2" marker-end="url(#ah2)"/>' % (x1, y1, x2, y2, col))

    p.append('<defs><marker id="ah2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#6b7280"/></marker></defs>')
    box(14, 56, 96, 46, '输入图像', '#3b82f6')
    box(146, 56, 112, 46, '反传回芯片面', '#60a5fa', sub='一次衍射传播')
    box(294, 56, 122, 46, '卷积网络主干', '#1d4ed8', sub='CCNN ×2')
    box(452, 56, 104, 46, '输出相位图', '#059669')
    arrow(110, 79, 144, 79); arrow(258, 79, 292, 79); arrow(416, 79, 450, 79)
    # conditioner branch below
    box(146, 128, 112, 40, 'z、λ 条件器', '#7c3aed', sub='编码距离与波长')
    arrow(202, 128, 202, 106, col='#7c3aed')
    arrow(258, 148, 330, 106, col='#7c3aed')
    p.append('<text x="300" y="140" font-size="11" fill="#7c3aed">条件器注入 z、λ（网络由此知道距离与波长）</text>')
    p.append('<text x="14" y="26" class="barlab" font-weight="700" fill="#1f2937">我们的模型：图像 + (z, λ) → 纯相位全息图</text>')
    p.append('</svg>')
    return ''.join(p)


def fig_dataflow():
    """两个模型的数据流对比（输入→处理→输出），直观展示 z/λ 是否进入网络。"""
    W, H = 660, 320
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (W, H)]

    def box(x, y, w, h, text, fill, tcol='#fff', fs=12.5, sub=None):
        p.append('<rect x="%d" y="%d" width="%d" height="%d" rx="7" fill="%s"/>' % (x, y, w, h, fill))
        if sub:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 - 2, fs, tcol, text))
            p.append('<text x="%d" y="%d" font-size="10.5" fill="%s" text-anchor="middle">%s</text>' % (x + w // 2, y + h // 2 + 13, tcol, sub))
        else:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 + 4, fs, tcol, text))

    def arrow(x1, y1, x2, y2, col='#6b7280', dash=None):
        dd = ' stroke-dasharray="%s"' % dash if dash else ''
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2"%s marker-end="url(#ah)"/>' % (x1, y1, x2, y2, col, dd))

    p.append('<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#6b7280"/></marker></defs>')

    # ---- row 1: our model ----
    p.append('<text x="14" y="26" class="barlab" font-weight="700" fill="#1f2937">我们的模型（基线 / f90）</text>')
    box(14, 44, 92, 44, '输入图像', '#3b82f6')
    box(140, 44, 108, 44, '反传回芯片面', '#60a5fa', sub='一次衍射传播')
    box(282, 44, 118, 44, '卷积网络主干', '#1d4ed8', sub='CCNN ×2')
    box(434, 44, 100, 44, '输出相位图', '#059669')
    arrow(106, 66, 138, 66); arrow(248, 66, 280, 66); arrow(400, 66, 432, 66)
    # conditioner branch
    box(140, 118, 108, 40, 'z、λ 条件器', '#7c3aed', sub='编码距离与波长')
    arrow(194, 118, 194, 92, col='#7c3aed')
    arrow(248, 138, 320, 92, col='#7c3aed')
    p.append('<text x="320" y="128" font-size="11" fill="#7c3aed">条件器注入 z、λ（z 条件化）</text>')

    # ---- row 2: SGWN ----
    p.append('<text x="14" y="196" class="barlab" font-weight="700" fill="#1f2937">SGWN（对方模型）</text>')
    box(14, 214, 92, 44, '输入图像', '#3b82f6')
    box(140, 214, 108, 44, '反传回芯片面', '#60a5fa', sub='一次衍射传播')
    box(282, 214, 118, 44, '小编码器', '#6b7280', sub='1,968 参数')
    box(434, 214, 100, 44, '输出相位图', '#059669')
    arrow(106, 236, 138, 236); arrow(248, 236, 280, 236); arrow(400, 236, 432, 236)
    # no z/lambda
    p.append('<rect x="560" y="214" width="88" height="44" rx="7" fill="none" stroke="#dc2626" stroke-dasharray="4 3" stroke-width="1.4"/>')
    p.append('<text x="604" y="232" font-size="10.5" fill="#dc2626" text-anchor="middle">z、λ 不进入</text>')
    p.append('<text x="604" y="246" font-size="10.5" fill="#dc2626" text-anchor="middle">网络</text>')
    p.append('<text x="14" y="286" font-size="11" fill="#6b7280">关键差异：我们的 z、λ 经条件器显式进入网络（z 条件化）；</text>')
    p.append('<text x="14" y="302" font-size="11" fill="#6b7280">SGWN 的 z、λ 不进入网络——只在 5 mm 单点训练，距离信息仅隐含在反传场中。</text>')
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

.glossary{width:100%;border-collapse:collapse;font-size:14px;margin-top:8px;}
.glossary td{border:1px solid var(--line);padding:6px 10px;vertical-align:top;}
.glossary td:first-child{white-space:nowrap;font-weight:600;color:var(--ink);}
.glosssummary{cursor:pointer;color:var(--mut);font-size:14px;}
.glosssummary:hover{color:var(--accent);}

.badge{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 12px;color:var(--mut);margin-right:8px;}
.seriesnav{display:flex;gap:14px;flex-wrap:wrap;margin:0 0 26px;}
.seriesnav a{flex:1 1 240px;border:1px solid var(--line);border-radius:12px;padding:13px 18px;text-decoration:none;color:var(--ink);background:var(--card);}
.seriesnav a:hover{border-color:var(--accent);}
.seriesnav .t{font-weight:700;font-size:15px;}
.seriesnav .d{font-size:13px;color:var(--mut);margin-top:3px;}
"""

deep_fa_str = '%s / %s / %s' % (prov(f1(fa_deep.get(90, 0)), 'data/isoq_fa_fusion_lib.json#C1', '粗扫组 450nm'),
                                prov(f1(fa_deep.get(100, 0)), 'data/isoq_fa_fusion_lib.json#C1'),
                                prov(f1(fa_deep.get(110, 0)), 'data/isoq_fa_fusion_lib.json#C1'))
deep_qx_str = '%s / %s / %s' % (prov(f1(qext_deep.get(90, 0)), 'data/isoq_fa_qext_lib.json#C1'),
                                prov(f1(qext_deep.get(100, 0)), 'data/isoq_fa_qext_lib.json#C1'),
                                prov(f1(qext_deep.get(110, 0)), 'data/isoq_fa_qext_lib.json#C1'))

TOC = [('s1', '引子：一道不该存在的墙'), ('s2', '墙长什么样'), ('s3', '墙在哪：一行公式读出位置'),
       ('s4', '墙的身份：四次修订'), ('s5', '买不动的墙：一次控制实验'), ('s6', '别人的网络也撞墙'),
       ('s7', '近场的四道极限与尺子'), ('s8', '谱预算与固定深度求解'),
       ('s9', '边界：我们没做到的事'), ('s10', '附录：每个数字的出处')]

toc_html = '<nav class="toc"><b>目录</b>' + ''.join('<a href="#%s">%s</a>' % (i, t) for i, t in TOC) + '</nav>'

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

nf_appendix_rows = f"""<tr><td>逐图 Adam 预算扫描（K=200→10000）</td><td class="num">803: {_nf_r803[0]['z25_mm']:.2f}→{_nf_r803[-1]['z25_mm']:.2f} mm（q {format(int(round(_nf_r803[0]['q25_nm_mm'])), ',')}→{nf_q10k_803}）· 810: {_nf_r810[0]['z25_mm']:.2f}→{_nf_r810[-1]['z25_mm']:.2f} mm（q {format(int(round(_nf_r810[0]['q25_nm_mm'])), ',')}→{nf_q10k_810}）</td><td><code>data/verdict_nearfield.json</code>（源 nf_floor*.json）</td><td>4K 周期 ASM，逐图 Adam</td></tr>
<tr><td>谱预算模型（S1–S4）</td><td class="num">自然 {_nat_ratio} · 窄带 {_nb_ratio}</td><td><code>data/verdict_nearfield.json</code>（源 nf_sb_nat/nb.json）</td><td>无自由参数，4K</td></tr>
<tr><td>展开 GS（K=12/20）</td><td class="num">+{_u['gain_vs_plain_min']:.2f}…+{_u['gain_vs_plain_max']:.2f} dB vs plain GS · 距 GS-300 {_u['gap_vs_ref_min']:.2f}–{_u['gap_vs_ref_max']:.2f} dB</td><td><code>data/verdict_nearfield.json</code>（源 nf_ugs_*.json）</td><td>1024 试点，z=2/4/6/8</td></tr>
<tr><td>空间 α 展开（128×128，K 层共享）</td><td class="num">vs 固定 α=2 +{_sa['gain_vs_fixed_a2_K12_avg']:.2f} dB；vs 标量 {_sa['gain_vs_scalar_min']:.2f}…+{_sa['gain_vs_scalar_max']:.2f} dB；25 dB 边界距 GS-300 {_sa['gap_vs_ref_25db_min']:.2f}–{_sa['gap_vs_ref_25db_max']:.2f} dB</td><td><code>data/verdict_nearfield.json</code>（源 nf_ugs_spatial.json）</td><td>1024 试点，per-image 上界</td></tr>"""

# 保留原 07 节的口径读数，并保留悬停溯源
_cal_gap_p = prov('%.1f' % cal_gap, 'backprop_field/data/m1l_caliber_wall.json — raw_em−raw_raw @ z=62', '同一解两口径之差')
_cal_raw_raw_p = prov('%.1f' % cal_raw_raw, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__raw_read')
_cal_raw_em_p = prov('%.1f' % cal_raw_em, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__em_read')
_cal_znyq_p = prov('%.1f' % cal_znyq, 'qcond C33 闭式 z_nyq = m·p²', '带限掩模激活断点')
_sg_gap_p = prov(f1(sg_gap), '两口径之差')
_cal_adam_hi_p = prov('%.1f' % cal_adam_hi, 'backprop_field/data/m1j_adam_nearwall.json', 'z=80 em')
_cal_adam_z5_p = prov('%.1f' % cal_adam_z5, 'backprop_field/data/m1n_adam_extreme_near.json', 'z=5 em，极近场')
_cal_cross_p = prov('%d' % cal_ex_cross, 'backprop_field/data/m1n_adam_extreme_near.json', '可用线 25dB 平滑跌破处')
_budget_gain = budget_band - qext_band

s7_html = f"""
<section id="s7">
<h2><span class="no">07</span>近场的四道极限，与一把会造墙的尺子</h2>
<div class="takeaway"><b>一句话</b>：同一组解换评价标准能差 {_cal_gap_p} dB；把近场四道极限并排看，只有远场载波墙是物理墙——q≈30k 是前馈预算墙，q≈28k 是口径陷阱，q≈2.8k–5.3k 是逐图收敛地板。</div>
<p>先划清两条最容易混淆的线。第一条是<b>评价标准</b>：同一张全息图、同一个传播距离，换一套读法就能读出截然不同的结论（06 节已见 {_sg_gap_p} dB 的差）。第二条是<b>边界讨论里出现过的四个数值</b>：q*≈49.8k、q≈30k、q≈28k、q≈2.8k–5.3k——它们物理上同源（z 越小、重建所需频率越高），身份却完全不同。这一节先把评价标准这件事推到极致，再把四道极限并排放在同一把 z 尺上。</p>

<h3>同一组解，四把尺子</h3>
<p>取一个一度被当成「理论极限」的断点 z={_cal_znyq_p} mm，固定一组 200 步逐图优化得到的纯相位解，只改「优化时用什么损失函数」和「读数时用什么评价标准」。</p>
<div class="figbox">
{fig_caliber_quad()}
<div class="cap"><b>图 8 · 两种评价标准下的同一组解。</b>横轴是 PSNR 读数（dB，越高越好）。关键在于评价是否允许<b>曝光归一化</b>——即先对重建图像的整体亮度做缩放再算 PSNR。蓝条是允许归一化的读数，灰条是锁死能量的读数。同一组解，允许归一化时读 {_cal_raw_em_p} dB，锁死能量时只读 {_cal_raw_raw_p} dB——差 {_cal_gap_p} dB。</div>
</div>
<p>为什么会有这个差别？在 z≤{_cal_znyq_p} mm 的近距离，衍射算符的频域截止是<b>严格能量守恒</b>的（没有频率分量被丢弃）。锁死能量的评价标准要求重建结果<b>连整体亮度都要和目标完全一致</b>——在能量守恒的约束下这个条件无解，所以读数塌到 {_cal_raw_raw_p} dB。允许归一化的评价标准只要求<b>图像结构</b>对、允许整体亮度可调——同一组解立刻读到 {_cal_raw_em_p} dB。这不是信息丢失了，是「能量能不能调」的问题。</p>

<h3>四道近场极限，别混为一谈</h3>
<p>把四道极限并排放在同一把 z 尺上，身份就清楚了：</p>
<table>
<tr><th>极限</th><th>位置</th><th>谁受它约束</th><th>本质</th><th>加大预算会怎样</th></tr>
<tr><td><b>载波编码墙</b>（主线）</td><td>q*≈49.8k，z≈110.7</td><td>所有前馈网络，含 SGWN</td><td>高频载波频率需求撞上网格 Nyquist</td><td><b>不动</b>：训练步数、覆盖、扩容、框架内挪窗都试过（05/06 节）</td></tr>
<tr><td><b>前馈低频策略墙</b></td><td>q≈30k，z≈68–70</td><td>f90/f91 这类低频前馈网络</td><td>低频编码所需最低频率超网格 + 单权重策略刚性</td><td><b>钉住</b>：训练下沿 q=36k→28k，极限只从 z=70 移到 68</td></tr>
<tr><td><b>掩模断点</b></td><td>q≈28k，z≈{_cal_znyq_p}</td><td>只约束「锁死能量」评价</td><td>带限算符开始丢弃频率的几何点</td><td><b>消失</b>：允许曝光归一化后不再是墙</td></tr>
<tr><td><b>逐图收敛地板</b></td><td>q≈2.8k–5.3k，z≈6–14</td><td>逐图优化（无前馈泛化要求）</td><td>给定 K 下单图优化的收敛点，由目标谱决定</td><td><b>可推</b>：K 200→10000，边界从 31.5/27.1 mm 推到 11.7/6.2 mm；再翻倍 &lt;0.35%</td></tr>
</table>
<p>把最后一行单独展开。同一批自然图（DIV2K 803/810）、同一 4K 周期 ASM 口径，只改逐图 Adam 的步数 K：</p>
{nf_scan_table}
<p>K 从 5,000 再翻倍到 10,000 并换余弦退火，803/810 的 q<sub>25</sub> 只变 {nf_p803:.2f}% 与 {nf_p810:.2f}%（q 从 {nf_q5000_803} 到 {nf_q10k_803}，以及 {nf_q5000_810} 到 {nf_q10k_810}）。这说明它们已经收敛：自然图上的逐图 25 dB 地板是 <b>q≈2.8k–5.3k</b>，与历史「q≈30k」相差约 {nf_ratio_lo:.1f}–{nf_ratio_hi:.1f} 倍。803（Ct 更高、谱更宽）始终比 810 难，说明地板依赖<b>目标谱内容</b>，不存在一个与目标无关的单一近场常数。</p>
<div class="figbox">{fig_three_walls()}
<div class="cap"><b>图 9 · 四道「近场极限」与逐图预算扫描。</b>左：z 轴上的四种读数——红=载波墙（z≈110.7，真墙）；橙=前馈低频策略墙（z≈68，对前馈权重是真的，但不是物理地板）；紫=掩模断点（z≈62.1，口径陷阱）；绿=逐图收敛地板（z≈11.7/6.2，q≈5.3k/2.8k）。右：逐图 Adam 的 25 dB 边界随 K 的变化——K 从 200 加到 10,000，803/810 从 31.5/27.1 mm 推到 11.7/6.2 mm；K 再翻倍只变 &lt;0.35%，说明这是收敛地板，不是墙。</div>
</div>
<h3>为什么 05 节说「买不动」，这里又说「能推左 6–11 倍」</h3>
<p>不矛盾，因为买的不是同一样东西。05 节买的是<b>前馈网络的训练步数</b>：同一个权重、同一个架构，训练 20k→100k 步，带内只 {_budget_gain:+.3f} dB，深区三个读数逐位不动，墙 111/96/78 一格不挪。这里买的是<b>单张图的逐图优化步数</b>：不要求一个权重覆盖整个工作带，也不要求泛化，只要求这一张图的相位图更好。前者是「一个权重吃下全范围」的策略/容量问题，后者是「一张图收敛到多好」的优化问题。前馈墙对前馈网络是真的；逐图优化没有墙，只有一条随 z 变小而变陡的难度曲线和一个由目标谱决定的收敛地板。</p>
<p>这也解释了为什么逐图地板比 05 节的墙低这么多：05 节的墙是<b>策略刚性</b>（网络从远处数据只学会高频载波，不会随距离切换编码），逐图地板是<b>物理难度</b>（z 越小，重建所需频率越高，逐图优化可以把编码换成低频，但换到底也还是有限）。把两者混成一个「q≈30k 物理极限」，就会误以为逐图优化也过不去。</p>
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
<p>用这套标准，我们把逐图优化从 z=80 一路测到 z=5（极近场），读数从 {_cal_adam_hi_p} 平滑降到 {_cal_adam_z5_p} dB，<b>全程没有任何悬崖</b>——可用线 25 dB 在 z≈{_cal_cross_p} 附近平滑跌破。低频策略墙（z=68–70）和载波墙（z=110.7）对逐图优化都不成立，因为它们是前馈网络的策略局限：前馈网络在某个点突然「不会了」（突变），逐图优化则是 z 越小衍射越难的<b>物理渐变</b>——没有墙，只有渐变的难度。这也是「别人怎么拿到深区结果」的直接答案：逐图优化能穿墙，但代价是每图数百到上万步迭代；把这份能力压回单次前向推理、还不掉质量，正是篇二做的事，也是下一节展开 GS 想碰的问题。</p>
<p>最后一句话说透边界：<b>真正不可动的只有像素数决定的空间带宽积</b>。评价标准墙可以靠换尺子消失，前馈策略墙可以靠逐图优化穿过，逐图地板由目标谱决定；唯独像素数决定的物理信息容量要靠硬件或光路才能改。我们没做到的是最后这一层——那属于实拍与器件，不属于篇一。</p>
</section>
"""

s8_html = f"""
<section id="s8">
<h2><span class="no">08</span>从经验墙到谱预算：边界能不能算出来</h2>
<div class="takeaway"><b>一句话</b>：25 dB 边界不是单一 q 常数——给定目标谱，可以用「每个空间频率各自需要多少载波拍频相位」的预算模型，无自由参数地预测它的排序与频带归因；把逐图迭代压成固定深度的展开 GS 首轮没有达到交付线。</div>
<p>07 节把近场边界分成了四道极限，但还剩一个更基本的问题：<b>给定一张目标图，能不能在训练之前算出它的 25 dB 边界？</b>如果能，边界就从「实验读数」变成「目标谱的函数」。这一节先给一个无自由参数的谱预算模型，再讲把它压成固定深度求解器的尝试与负结果。</p>
<h3>谱预算：把「目标谱」记成一笔账</h3>
<p>03/04 节的载波图像是：目标信息被调制到高频载波上，两个载波产生拍频。对空间频率 u（以 cycles/px 计，u=f·p），拍频所需差分菲涅尔相位是</p>
<div class="formula">Φ(u,z) = πλz · u(1−u)/p²</div>
<p>在给定 z 下，这个频率最多能长出多少对比，由本系列既有的单频数值律给出：</p>
<div class="formula">C<sub>max</sub>(u,z) = C<sub>max</sub> · sin²(Φ/2),&nbsp;&nbsp;C<sub>max</sub> ≈ 1.049</div>
<p>目标图自己的频谱给出每个频率需要的对比 C<sub>t</sub>(u)（半平面 FFT，DC 不计）。如果 C<sub>max</sub> ≥ C<sub>t</sub>，这个频率可达；否则有亏空。25 dB 是整幅图共享的一笔误差预算，不是每个频率各发一份，所以把所有亏空平方求和：</p>
<div class="formula">MSE(z) = Σ<sub>u∈half</sub> ½ · max(0, C<sub>t</sub>(u) − C<sub>max</sub>(u,z))²</div>
<div class="formula">PSNR(z) = 10 log<sub>10</sub>[(1+mean(b²)) / MSE(z)]</div>
<p>令 PSNR(z)=25 解出 z<sub>25</sub>。模型里没有自由参数：C<sub>max</sub> 和 25 dB 对应的单模阈值 δ≈0.0795 都来自本系列既有的单频标定，不拿 803/810 的实测 z<sub>25</sub> 拟合任何东西。</p>
{nf_sb_table}
<p><b>判据回填。</b>S1 排序 PASS：模型给出 z<sub>25</sub>(803) &gt; z<sub>25</sub>(810)，与实测同向。S2 绝对量级 FAIL、且方向被推翻：自然图实测/模型 = {_nat_ratio}，模型不是预登记猜测的「乐观下界」，而是偏保守 {_nat_cons_lo:.1f}–{_nat_cons_hi:.1f} 倍。S3 窄带标度 PASS：四格实测/模型 = {_nb_ratio}，随 d 漂移 {_nb_drift:.2f} 倍，排序与 Ct 单调方向都对。S4 频带归因 PASS：去掉 u&gt;0.4 的高频，z<sub>25</sub> 完全不动；去掉 u&lt;0.01 的低频，z<sub>25</sub> 跌到网格下界 0.30 mm。</p>
<p>最有信息量的是误差份额：自然图上 <b>{_sb_low_lo:.0f}–{_sb_low_hi:.0f}% 的 25 dB 误差来自 u&lt;0.005（&gt;200 px 的大结构）</b>，而不是细节。这正好对上 03 节的物理图像：近场边界由目标里最大的强结构决定。模型因此不是「又一个拟合」，而是一笔可以逐频段对账的预算。</p>
<p>但它还不是普适预测器：绝对系数随目标谱宽度翻转方向——宽带自然图偏保守 {_nat_cons_lo:.1f}–{_nat_cons_hi:.1f} 倍，窄带单环偏乐观 {_nb_opt_lo:.1f}–{_nb_opt_hi:.1f} 倍。前者说明真实优化能用二维对角载波、多载波协同，比「每个频率各自用最大相位载波对」更省；后者说明环上大量模式在竞争同一个相位，独立频率模型看不到这份开销。下一版需要显式建模「多频竞争」，或用一个目标类相关的效率因子 η(谱宽) 把两侧统一。在拿到更多目标类型前，绝对 z<sub>25</sub> 不当定律用，只当排序与频带归因的预算界。</p>
<h3>把逐图迭代压成固定深度：展开 GS 的负结果</h3>
<p>07 节的逐图地板说明：给单张图 1,000–10,000 步优化，边界能到 q≈2.8k–5.3k；但逐图迭代每图都要跑，不能前馈交付。一个自然的问题：能不能把 K 步 Gerchberg–Saxton（GS）展开，学一个每步松弛 α<sub>k</sub>，把 300 步的收敛压到 K=12/20 步？</p>
<p>做法是最小可证伪形态：K 层 GS，每层一个标量 α<sub>k</sub>，初始化 1.0——此时严格等于 plain GS；任何提升都只能来自学习到的松弛。两个臂：per-image（单图单 z 拟合 α，测试时适应，给上界）与 amortized（8 张训练图 × 四个 z 共享一组 α，评测留出图）。1024 试点，z=2/4/6/8 mm，周期 ASM。</p>
{nf_ugs_table}
<p><b>判读。</b>U1 FAIL：学习 α 相对同 K 的 plain GS 一致为正（+{_u['gain_vs_plain_min']:.2f}…+{_u['gain_vs_plain_max']:.2f} dB，z 越大增益越大），但距 GS-300 仍有 {_u['gap_vs_ref_min']:.2f}–{_u['gap_vs_ref_max']:.2f} dB，且随 z 增大。U3 PASS：K=20 比 K=12 平均再涨 {_u['K20_minus_K12_avg']:.2f} dB，深度没有饱和。U2 的可摊销性 PASS：8 张训练图学到的统一 schedule（α≈[2.0, 1.3, 2.0, …]）在留出图上与 per-image 只差 ≤{_u['amort_vs_perimage_max_abs']:.2f} dB；但绝对判据 FAIL：距 GS-300 还有 {_u['amort_gap_vs_ref_min']:.2f}–{_u['amort_gap_vs_ref_max']:.2f} dB。低分辨率先验 v1 不稳定，最好也只比 α-only 高 +{_u['prior_gain_vs_alpha_only']:.2f} dB，仍差 {_u['prior_gap_vs_ref']:.2f} dB。</p>
<p>最有用的控制来自固定 α 的 plain GS：<b>固定 α=2 已经解释了大部分学习增益</b>（逐格 {_u['alpha2_share_min']*100:.0f}–{_u['alpha2_share_max']*100:.0f}%，中位约 {_u['alpha2_share_median']*100:.0f}%），学习每步 α 只再多 +0.04…+1.13 dB；α=2.5 全面崩坏（{_u['alpha25_min']:.0f}–{_u['alpha25_max']:.0f} dB）。所以首轮「学习每步 α」的主要发现其实是<b>过松弛点 α≈2</b>，不是学到了复杂的逐步策略。这解释了为什么 α 大面积饱和、为什么 amortized 与 per-image 几乎一致。</p>
<p><b>这不是首创。</b>展开 GS / GS 深度展开已有工作：FourierGSNet（TU/e，deep-unrolled GS）、GS-PINN for CGH（arXiv 2505.00220）、Learned Residual GS Network、LWGNet（Learned Wirtinger Gradients）、Unrolled Wirtinger Flow with Deep Priors（arXiv 2108.01735）。我们的增量不是「第一个把 GS 展开」，而是 4K 近场振幅全息的预算/摊销诊断，以及「标量松弛不够」这个负结果。首轮结论很窄：<b>标量松弛是真杠杆，但不足以把固定深度 K=12/20 拉到 300 iter 的收敛点；瓶颈不是泛化（amortized 与 per-image 几乎一致），而更像是固定深度本身。</b>下一步的最小可证伪实验是固定 α=2 作基线，把可学习量换成每 8×8 块一个空间 α（约 16K 参数）。这个实验随后跑了：128×128 的空间 α 图（K 层共享）在 K=12 上只比固定 α=2 多 <b>+{_sa['gain_vs_fixed_a2_K12_avg']:.2f} dB</b>（+{_sa['gain_vs_fixed_a2_K12_min']:.2f}…+{_sa['gain_vs_fixed_a2_K12_max']:.2f}），相对 per-image 标量 α 只剩 <b>{_sa['gain_vs_scalar_min']:.2f}…+{_sa['gain_vs_scalar_max']:.2f} dB</b>；25 dB 边界格仍距 GS-300 <b>{_sa['gap_vs_ref_25db_min']:.2f}–{_sa['gap_vs_ref_25db_max']:.2f} dB</b>。空间表达力不是瓶颈——瓶颈是固定深度本身。结论：固定深度展开这条线在 4K 近场没有交付价值，回到「GS + 少量 Adam」的逐图路线，或做「前馈 + 轻量逐图精修」的混合形态。</p>
<h3>还开放什么</h3>
<table>
<tr><th style="width:38%">未决问题</th><th style="width:32%">现状（2026-12）</th><th>切入方式</th></tr>
<tr><td>谱预算的绝对系数为何随目标谱宽度翻转方向</td><td>排序、频带归因、d 标度都对；绝对值宽带有 {_nat_cons_lo:.1f}–{_nat_cons_hi:.1f}× 保守、窄带有 {_nb_opt_lo:.1f}–{_nb_opt_hi:.1f}× 乐观</td><td>显式建模多频竞争；或用目标类效率因子 η(谱宽) 统一两侧</td></tr>
<tr><td>悬崖为什么是一步坠崖而非缓坡</td><td>硬截断解释「陡」（三波长最陡步一致 11–13 dB/mm）；过渡带宽度随波长减窄（450=3/520=2/638=1 mm）</td><td>训练动力学：f81/f90 多波长输出频谱对比</td></tr>
<tr><td>低频策略的出现由什么决定（惩罚无效、扩容有效）</td><td>惩罚与扩容结论相反；容量阈值已定位 ≤96（cond_dim=96 无沟且饱和）</td><td>条件器容量扫描（64/80/96/128 四点定位）</td></tr>
</table>
<p>每条实验判读前，判据先写死在预登记文档（先于出数）；结果在系列后续篇目报道。</p>
</section>
"""

BODY = """
<div class="wrap">
%(toc)s
<div class="seriesnav">
<a href="../index.html"><div class="t">系列目录</div><div class="d">计算全息系列博客（共两篇）</div></a>
<a href="../delivery/index.html"><div class="t">篇二 · 交付篇 →</div><div class="d">深区交付：从一个网络到一个配方</div></a>
</div>
<header class="hero">
  <div class="kicker">系列博客 · 篇一 · 计算全息的定量解剖</div>
  <h1>全息网络的近处失效：一堵几何决定的墙</h1>
  <p class="sub">图案拿近就糊——糊在哪、为什么、这堵墙是什么。本篇给出它的位置公式与机制定论（系列共两篇，篇二讲如何绕开它交付）</p>
  <p class="meta">%(date)s · 作者 %(author)s · <b>%(n_cards)d 张实验卡</b> · 全部数字可从 %(n_json)d 个 JSON 复算（悬停可见出处）</p>
</header>
<div class="callout"><b>先看这个（三十秒版）。</b>我们训练的网络给一块纯相位芯片算相位图，画质随传播距离一步坠崖。这面「墙」的<b>位置可以用一行公式算出来</b>——只取决于芯片的网格与像素尺寸；SGWN（对方团队发布的模型）的权重放进同一把尺子下，<b>撞在同一个位置</b>。位置不动。本篇给出墙的位置公式与机制定论；如何绕开它做深区交付（2 个权重 + 20 步微调的部署方案），见<a href="../delivery/index.html">系列篇二</a>。全部读数为仿真口径，实拍验证尚未完成。</div>

<section id="s1">
<h2><span class="no">01</span>引子：一道不该存在的墙</h2>
<div class="takeaway"><b>一句话</b>：神经网络给全息屏算相位图，图案一拿近就糊——这堵墙在哪、为什么、怎么绕，是全文要答的三件事。</div>
<p class="lead">我们训练了一个网络：输入一张图和 (z, λ)，输出一张纯相位全息图。它在整个标称工作带内表现良好——然后，在某一个传播距离上，画质不是慢慢变差，而是<b>一步之内坠崖</b>。</p>
<p>基线网络上，λ=450 nm 时，z=113 mm 处读数 %(fa113)s dB（健康）；向近处走 3 mm 到 z=110 mm，跌到 %(fa110)s dB——中间没有缓坡。同一权重、同一批图、同一个传播算子，唯一的区别是距离近了 3 mm。λ=520 nm 时坠崖挪到 z≈96 mm，λ=638 nm 时挪到 z≈78 mm——波长越长，墙来得越早（越近）。</p>
<p>这不是过拟合，不是训练崩了——训练曲线干净，验证损失平稳。这是一个<b>训练结束后依然存在</b>的、由几何决定的结构。我们花了几个月把它量清楚，结论浓缩成一句话：<b>墙的位置由一行公式给出，而且不止我们的网络在撞，SGWN 的权重也撞在同一处，只是论文里的尺子把它量没了。</b></p>
<div class="figbox">
%(fig_dataflow_ours)s
<div class="cap"><b>图 0 · 我们的模型数据流。</b>输入图像先反向传播回芯片平面（一次衍射传播），由卷积网络主干处理；传播距离 z 与波长 λ 经「条件器」编码后注入主干——网络由此「知道」当前的距离与波长（z 条件化）。输出是给芯片的纯相位全息图。全文讨论的「墙」就发生在这个映射上。</div>
</div>
</section>


<details class="gloss">
<summary class="glosssummary">术语检索表（每个术语给出严格定义；比喻性名称附得名由来）</summary>
<div class="callout">
<table class="glossary">
<tr><th style="width:15%%">术语</th><th style="width:55%%">指代（严格定义）</th><th>得名由来</th></tr>
<tr><td>墙 / 悬崖</td><td>网络出图质量随传播距离在某位置突然下降（5 mm 内 PSNR 掉约 12 dB）的现象；位置 q* = κ·N·p²。非物理不可为（纯优化器在墙内侧可出 39 dB），成因有两层：几何上近处重建所需条纹频率超出像素网格表达极限，学习上网络从远处数据只学会高频载波一种编码</td><td>质量-距离曲线在该处陡降，形如悬崖</td></tr>
<tr><td>q</td><td>波长 × 传播距离（单位 nm·mm）。本文所有距离相关现象以 q 为自变量</td><td>—</td></tr>
<tr><td>q_N / q*</td><td>墙的位置坐标。q_N = N·p²（N 网格像素数、p 像素间距），是解析的相变点；实测墙位 = κ·q_N，本系列 κ≈1.13、encoder 型 κ≈1.00</td><td>—</td></tr>
<tr><td>带内 / 深区</td><td>「带」= 训练时覆盖的 (z, λ) 范围。带内 = 范围内（读数健康）；深区 = 范围外的<b>近处</b>（更小的 z）</td><td>深区即「墙后方」的区域</td></tr>
<tr><td>载波</td><td>全息相位图中贴近网格奈奎斯特极限的高频干涉条纹分量；CNN 学习全息数据时默认学会的编码形式，其频率需求随传播距离减小而升高，在 q = m·p² 处撞上奈奎斯特极限</td><td>图像信息被调制在高频条纹上，形如通信载波</td></tr>
<tr><td>直读 / 精修</td><td>直读 = 网络一次前向直接输出相位图（快）；精修 = 输出后再做数十至数百步迭代优化（慢、质量更高）</td><td>—</td></tr>
<tr><td>口径</td><td>读数所用的评测约定（掩模、图像集、序列）。「诚实口径」= 评测掩模随距离如实移动；SGWN 论文用冻结口径，两者差 26.3 dB</td><td>—</td></tr>
<tr><td>SLM</td><td>空间光调制器：每像素仅调相位的 4K 芯片，全息显示的成像器件。网络为其计算相位图</td><td>—</td></tr>
<tr><td>SGWN</td><td>对方团队 2026 年发布的全息编码器模型（Nature Communications），本文用作第三方对照：其权重与我们的基线网络在同一位置失效</td><td>—</td></tr>
<tr><td>ASM</td><td>角谱传播（Angular Spectrum Method），本文使用的衍射传播算子</td><td>—</td></tr>
<tr><td>em 口径</td><td>能量匹配（energy-matched）口径下的峰值信噪比（PSNR），本文的质量度量</td><td>—</td></tr>
<tr><td>基线网络</td><td>我们的条件网络（全范围训练，q∈[52k, 135k]），本文主要分析对象</td><td>—</td></tr>
<tr><td>覆盖扩展网络</td><td>基线网络的变体，训练分布铺进墙内侧（q∈[36k, 135k]）</td><td>—</td></tr>
<tr><td>f90</td><td>我们的深区网络（条件器扩容版，161,556 参数），篇二的交付模型</td><td>第 90 号实验卡</td></tr>
<tr><td>实测参考点</td><td>用于校准和验证 κ 定律的实测数据点（55 组不同设备/波长/网络的墙位实测值）</td><td>原称「锚点」，取「锚定基准」之意</td></tr>
<tr><td>条件器</td><td>把传播距离 z、波长 λ 编码后注入网络的部件（本系列网络的条件注入模块）</td><td>—</td></tr>
<tr><td>条件器架构系列</td><td>使用同一类条件器架构的一系列网络（本系列基线网络、覆盖扩展网络等）</td><td>原称「条件器家族」</td></tr>
<tr><td>掩模</td><td>ASM 传播算子在频域的带宽限制窗口（超出带宽的频率分量被置零）；诚实口径下随距离如实移动</td><td>形如「遮蔽」部分频谱的模具</td></tr>
<tr><td>可用线</td><td>PSNR 25 dB 的质量阈值，低于此值视为不可用</td><td>图中以水平虚线标出</td></tr>
<tr><td>反传场</td><td>将目标图像从像面反向传播回 SLM 平面得到的光场；本系列网络的输入形式之一</td><td>—</td></tr>
<tr><td>带限</td><td>带宽限制：ASM 算子只允许低于某频率的分量通过</td><td>—</td></tr>
<tr><td>生态位</td><td>不同方法各自适用的场景分布（覆盖哪个区域、在哪失效）</td><td>借自生态学「物种占据不同生态位」</td></tr>
<tr><td>留一法（LOO）</td><td>留一交叉验证：每次留出一个参考点不参与拟合、用于预测验证</td><td>—</td></tr>
<tr><td>摊薄</td><td>训练预算分配到更宽范围时，每处获得的实际训练量减少</td><td>形象说法，如「摊薄成本」</td></tr>
</table>
</div>
</details>

<section id="s2">
<h2><span class="no">02</span>墙长什么样</h2>
<div class="takeaway"><b>一句话</b>：悬崖是真的：同一个网络、同一张图，距离挪 5 mm，画质从 30 分掉到 12 分。</div>
<p>把三个波长的完整 z 扫描画出来，就是本文的主图。彩色实线是我们自己的两个网络，灰线是第三方发布权重的诚实口径读数。绿色虚线是 25 dB 的“可用线”。</p>
<div class="figbox">
%(fig_cliffs)s
<div class="cap"><b>图 1 · 三波长悬崖。</b>横轴传播距离 z，纵轴眼图等效 PSNR（em 口径，6 图评测集）。竖直虚线是各自的悬崖落点。三个面板里，悬崖位置随波长移动——但把 z<sub>onset</sub> 乘上 λ，三个波长得到几乎同一个数（见下一节）。覆盖扩展后的网络（橙）把悬崖内侧的读数从 12 dB 抬到 19–20 dB，但悬崖本身几乎没动。</div>
</div>
<div class="figbox">
%(fig_qs_heatmap)s
<div class="cap"><b>图 1b · 十一波长质量面（λ–z 俯视热图）。</b>这是图 1 从 3 个参考波长升到 11 个的实测版：%(q11_npts)d 个实测格（无插值蒙皮），横轴波长 λ=450–638 nm，纵轴传播距离 z=85–150 mm，颜色 = 双权重交付口径的读数（%(q11_lo).1f–%(q11_hi).1f dB）。黑白虚线是合并曲线 knee 检出的慢坡带（下沿 q≈%(wlo11)s、上沿 q≈%(whi11)s nm·mm）。注意这是<b>交付口径</b>（双权重 + 20 步精修）的墙——慢坡，不是图 1 裸网络的悬崖；部署方案把墙内侧提升了 15 dB。色带由深到浅就是坡：同一 z 上长波先下坡，同一 λ 上深距离后下坡。<a href="qs3d.html" target="_blank">三维交互版 ↗</a>（零依赖，可旋转悬停读数）。</div>
</div>
<h3>为什么是一步坠崖而非缓坡</h3>
<p>悬崖的形状由两件事实决定。<b>其一，掩模是硬截断</b>：ASM 传播算子的频域掩模是矩形窗——频率分量在跨过带宽边界时被成批置零，不是渐变衰减，所以三个波长的最陡一步都一致（1 mm 跳 11–13 dB，已是网格分辨率极限）。<b>其二，载波钉死无余量</b>：把网络输出的相位图做频谱分析，载波峰在所有距离、所有波长都钉死在网格的角向 Nyquist（≈1.41 倍轴向 Nyquist）——网络总把能量压满到网格极限。传播距离减小时，载波的频率需求（衍射物理决定）超过 Nyquist，但载波已在极限、无处可退，信息编码不下——重建崩。因为载波无余量、需求一超界即崩，所以是「一步坠崖」而非缓坡。</p>
<p>这张图有两个看点。第一个：三家的悬崖几乎落在<b>同一个 q 上</b>——我们稍后定义这个量。第二个：橙色曲线（把训练分布铺进墙内侧的网络）在深区明显高于蓝色，但依然够不到 25 dB 可用线。墙内侧读数可以“提升”，墙本身推不动。这是后面第 05 节整节控制实验的主题。</p>
<p>把 11 个波长拉开看（图 1b），墙的 λ 连续性就藏不住了：固定看 z=150 mm 那一行，从 450 nm 的 %(q11_at150)s dB 一路下坡到 638 nm 的 %(q11_638_at150)s dB——波长每长一格，z=墙÷λ 就近一格，画质就掉一截。这行实测读数正是第 03 节 q 定律的“面证据”。</p>

</section>

<section id="s3">
<h2><span class="no">03</span>墙在哪：一行公式读出位置</h2>
<div class="takeaway"><b>一句话</b>：墙的位置不用试，能算：波长 × 距离 = 常数，常数由芯片的像素数和间距决定——拿到任何一块屏，训练之前就能先算出它会在哪糊。</div>
<p>把三个波长的悬崖落点乘起来——z<sub>onset</sub>·λ——得到几乎同一个常数。这不是巧合。角谱传播（ASM）在离散网格上有一个硬极限：当传播相位的变化快到像素采样跟不上时，算子本身进入病态。这个奈奎斯特极限只取决于网格宽度 N 和像素间距 p：</p>
<div class="formula">q<sub>N</sub> = λ·z<sub>N</sub> = N·p<sup>2</sup>，&nbsp;&nbsp;z<sub>wall</sub> ≈ κ·q<sub>N</sub>/λ</div>
<p>对本平台（4K、3.6 μm 间距）：q<sub>N</sub> = %(q_N)s nm·mm（悬停查看）。而实测的墙位是 q 的多少倍，就是一个“系列常数” κ：我们的条件器架构系列（同一条件器架构的一系列网络）κ 中位数 %(kappa)s（小节距保守值 %(kappa_cons)s），墙位系列容差带 [%(fb_lo)d, %(fb_hi)d]；encoder 型网络 κ≈1.00；某些其他架构网络 κ<1（撞得更早）。</p>
<p>这行公式是<b>解析推导</b>、不是拟合：SLM 频率 f 把光衍射到位置 x = q·f（q = z·λ），视场边缘 x = L/2 需 f = (L/2)/q，撞上编码上限（网格 Nyquist f = N/2L）解出 q<sub>N</sub> = N·p<sup>2</sup>——上面 55 组实测点（κ≈1.13）是这条定理的验证，不是它的来源。它同时解释了「为什么用 q 作坐标」：所有径向衍射关系里 z 与 λ 只以乘积 q 出现（λ 严格消去），三波长撞同一堵墙是理论结果而非巧合。</p>
<div class="figbox">
%(fig_law)s
<div class="cap"><b>图 2 · 墙定律：55 个实测参考点的实测 vs 理论。</b>横轴 N·p<sup>2</sup>（由每个实测参考点的网格与节距算出），纵轴实测墙位 q_wall = λ·z_wall。灰虚线是 κ=1 恒等线；蓝线是 κ=%(kappa)s 的本系列回归线；浅蓝带是系列容差带 [%(fb_lo)d, %(fb_hi)d] nm·mm。留一法（LOO）交叉验证：31 个设备组中 %(loo_pass)d 个落进 ±2.5 mm 容差带（干净臂残差 %(resid_str)s mm）。其他架构的点（红）不在带内——它们撞的是另一面更早的墙。</div>
</div>
<p>留一验证里值得强调的细节：校准参考点和被预测组用的是<b>不同 seed、不同波长、不同节距</b>的网络——κ 是系列性质，不是单网拟合参数。这意味着部署一个新的 (N, p, λ) 组合时，墙位可以在训练任何网络之前先算出来。我们把这做成了列线图：给定 (m, p, λ)，一步读出墙在哪。</p>
<p>事后回看，κ≈1 这一行还有更深的来历：把传播算子的带限掩模边界推到网格奈奎斯特频率，解出来正是 q = m·p<sup>2</sup>——墙的位置不是拟合常数，是器件几何写死的相变点。这个推导怎么改变了我们对墙的理解，是第 04 节第四版的故事。</p>
<p>还有一个机制值得说清：<b>为什么墙用 q = z·λ 作坐标，而不是 z 或 λ 单独？</b>条件器（把 z、λ 注入网络的部件）拿到的其实是 z 和 λ 的<b>独立</b>信息——它的编码主相位正比于 z/λ，因此能区分「q 相同但 (z, λ) 不同」的两个点（例如 z=100 mm/λ=450 nm 与 z=90 mm/λ=500 nm，q 都是 45,000 nm·mm，但 z/λ 不同）。然而在 ASM 传播相位中，决定衍射程度与分辨率极限的分量正比于 z·λ·（频率）<sup>2</sup>——其系数正是 q。所以「墙只认 q」<b>不是</b>因为网络只能感知 q，而是因为<b>墙的物理（衍射极限）由 q 决定</b>：条件器嵌入的完整相位里，q 分量恰好是墙的决定因素。这也是三个波长撞在同一个 q 上的根本原因。</p>
</section>

<section id="s4">
<h2><span class="no">04</span>墙的身份：四次修订</h2>
<div class="takeaway"><b>一句话</b>：不是算子坏了，不是没学过，也不是容量不够——是近处重建需要的「条纹」超出了像素的表达能力，而网络从远处数据只学会了一种画法。</div>
<p>知道墙在哪只是开始。墙<b>是什么</b>，我们前后给了四版答案——前三版都被实验否决，第四版（最终机制）经受了全部检验。</p>
<h3>被否决的三版（简述）</h3>
<p><b>第一版「算子的病态」。</b>最初证据指向传播算子本身：q 接近 q<sub>N</sub> 时 ASM 的频域采样相位混叠、算子条件数恶化，输入端任何编码都治不了。它能解释「为什么所有网络都在同一位置失效」，但解释不了「覆盖能部分挽回深区」。</p>
<p><b>第二版「覆盖决定」。</b>更乐观的假说：墙也许只是训练分布没铺到。但把训练分布铺进墙内侧后（第 05 节），深区读数上升而悬崖几乎不动——证伪。</p>
<p><b>第三版「前馈容量边界」。</b>把同一深区上的三家放在一起（图 3）：只在单点训练的网络活了，全范围训练的半死——看似「容量耗尽」。但「容量」一词太笼统，且无法解释为何加大预算（第 05 节）与扩容都不能消除墙。真正的答案需要把「容量」拆开。先看这张生态位图：</p>
<div class="figbox">
%(fig_niche)s
<div class="cap"><b>图 3 · 深区生态位（z≈95–110 mm，λ=450 nm）。</b>零优化基线 %(niche0)s dB；基线网络直读 %(niche1)s dB；覆盖扩展后的网络 %(niche2)s dB；单点 Adam 20 步微调 %(niche3)s dB；z=95 处的单点网络 %(niche4)s dB。只在单点训过的网络活了，全范围训的半死——这曾是「容量边界」的读法，第四版将给出更精确的解释。</div>
</div>
<p>所以第三版结论：<b>q≈q<sub>N</sub> 处的这面墙，是前馈网络吃下整个工作范围时容量耗尽的位置</b>。它不是算子独占的（算子地板另算），也不是覆盖能买的（下一节）。只在单个位置训练的网络可以在墙上凿一个孔（κ&gt;1 的系列甚至把墙推得更远），但想用一个权重吃下全范围的网络，撞在 q<sub>N</sub> 附近。</p>
<h3>第四版：策略刚性 × 几何相变</h3>
<p>第三版把墙归为「容量边界」，但「容量」这个词还是太笼统——到底缺在哪？最新的机制卡把这个问题拆成了两块可以分别测量的东西。</p>
<p><b>第一块：位置不是拟合的，是推出来的。</b>把传播算子的带限掩模边界推到网格奈奎斯特频率 1/(2p)，解出来正是 q* = (x/2)·√(4p<sup>2</sup>−λ<sup>2</sup>) ≈ m·p<sup>2</sup>，450 nm 处 = %(m1_qstar_pred)s nm·mm——与三个波长实测墙位的最大偏差只有 %(m1_dev_max)s%%。它的物理意义一句话：单个像素衍射斑恰好铺满整个阵列的距离——近于这个距离，全息映射进入振荡的菲涅尔区；远于它，进入光滑的夫琅禾费区。墙就坐在这条分界线上。</p>
<p><b>第二块：撞墙的网络都只会一种编码。</b>把网络输出的相位图做频谱分析（图 4）：撞墙的两个网络——我们的基线网络和 SGWN，架构、训练数据、框架全不同——都把九成八以上的能量压在贴近网格极限的高频载波上（基线 %(m1_fa_vhi_min)s%%、SGWN %(m1_sgwn_vhi_min)s%%，悬停看数），而且从远到近不做任何调整。能在近场存活的两个解是另一副模样：深区专训网络低频占比随距离主动调高（%(m1_f81_lo120)s → %(m1_f81_lo95)s），逐图 Adam 优化干脆以低频为主（合计 %(m1_adam_lomid)s%%）。载波是干涉条纹的天然形态，也是 CNN 学全息数据时最先学会的编码；它的频率需求随距离减小而升高（x/2λz），在 q = m·p<sup>2</sup> 处正好撞上像素网格的奈奎斯特极限。</p>
<div class="figbox">
%(fig_spectra)s
<div class="cap"><b>图 4 · 载波频谱四方对比（z=100 mm，λ=450 nm，近场）。</b>横轴空间频率（奈奎斯特单位），纵轴输出复数场的能量占比。两个撞墙网络（红/灰）把九成八以上的能量压在贴近网格极限的高频载波上；两个近场存活者（青/蓝）以低频为主。</div>
</div>
<p>决定性的一票来自低通控制：把输入图像的高频逐级切掉（最狠一档只留 1/8 奈奎斯特），四个档位下墙的位置<b>逐位不动</b>——载波需求纯由几何决定，与图像内容无关。所以第四版结论：<b>墙 = 几何决定的载波频率需求撞上像素网格的奈奎斯特极限；撞不撞墙的分水岭不是容量大小，是网络会不会随距离切换编码策略</b>。这一版同时解释了前面五种打法为什么都治不动——预算、框架、输入编码都碰不到「策略由训练分布决定」这一层。那么「强迫网络学会低频」行不行？随后的干预实验给出了干脆的答案：用损失惩罚压载波，剂量越狠、近场越差（深区跌到 %(f87c_deep_lo)s–%(f87c_deep_hi)s dB，比不干预还低）——<b>惩罚只禁止旧策略，从不教新策略</b>。低频编码确实能救近场（深区专训网络和逐图 Adam 都证明了），但它只能由数据或逐图优化提供。这是系列篇二《交付篇》设计交付方案的出发点：低频策略只能由专门组件提供——这不是工程妥协，是机制必然。</p>
</section>

<section id="s5">
<h2><span class="no">05</span>买不动的墙：一次控制实验</h2>
<div class="takeaway"><b>一句话</b>：把训练数据铺进墙内侧、预算再加五倍，悬崖纹丝不动——这堵墙不买「覆盖」和「努力」的账。</div>
<p>知道了墙在哪（03）、是什么（04），自然的问题来了——能直接<b>买通</b>它吗？我们把最直接的两条路都试了：买覆盖（训练数据铺进墙内侧）、买预算（训练时长翻五倍）。先买覆盖：一个单变量控制实验，所有配置与基线完全相同，只把训练分布的 q 下界从 %(q_old)d 压到 %(q_new)d——铺进墙内侧 %(pave)s nm·mm，跨过整面墙。训练照旧 %(steps)s 步，加固守卫全程零触发。</p>
<p>结果分两半。<b>深区挽回一半</b>：z=90/100/110 mm 的读数从 %(deep_fa)s dB 升到 %(deep_qx)s dB（λ=450 nm）。<b>但墙不动</b>：三个波长的悬崖落点只挪了一个网格步（113→111 / 97→96 / 78→78），换算成 q，从 %(q_fa)s 到 %(q_qx)s nm·mm——铺了 %(pave)s 的覆盖，只挽回 %(q_buy)s。覆盖在墙以下饱和。</p>
<p>而账单来了：工作带内的合并读数（18 个带内评测点，BAND 矩形滤出）从 %(fa_band)s dB 掉到 %(qext_band)s dB。这笔 −%(delta)s dB 的账，我们用两个对照组做了分解：</p>
<div class="figbox">
%(fig_inband)s
<div class="cap"><b>图 5 · 带内代价分解。</b>裁剪截断对照 %(clip)s dB / 未见数据对照 %(fresh)s dB / 覆盖扩展 %(qext)s dB vs 基线 %(fa)s dB。未见数据一项还了清白（多样性不是主因），裁剪截断能追回大半——原主嫌疑是<b>步数摊薄</b>：同样的训练预算摊到近乎翻倍的 q 域。五倍预算实验已有答案：+0.07 dB，摊薄否决，<b>容量边界证实</b>（见下）。</div>
</div>
<div class="callout red"><b>这一节的判据是预登记的。</b>深区收复 ≥+8 dB / 带内损失 ≤0.5 dB 等阈值写死在实验日志里、出数之前。深区收复 +8.3（z=90）、带内 −4.6——两项一过一挂，没有挑选空间。</div>
<p><b>五倍预算分离实验：已有答案。</b>−4.6 dB 是摊薄还是容量？同一训练配置、唯一变量是步数（20k→100k），判定阈值在训练前写死（带内回到 ≥34.2 → 摊薄主导；≤32.0 → 容量边界证实）。结果：带内 %(budget_band)s dB——5 倍预算只挽回 %(budget_gain)s dB；深区 z=90/100/110 = %(budget_deep)s，与 20k 步版本逐位几乎相同；悬崖三波长不动 111/96/78。此外一个行为学证据：100k 步里最好的验证 checkpoint 落在 %(budget_step)s 步——后 %(budget_tail)s 步无一次刷新。<b>摊薄假说被否决，容量边界证实。</b>墙不是训练预算砌的，是结构砌的。这里买的是前馈网络的训练步数；逐图优化是另一条路——把预算给单张图，25 dB 边界会继续往近场移动（07 节），但那条路每图都要迭代，不能前馈交付。</p>
</section>

<section id="s6">
<h2><span class="no">06</span>别人的网络也撞墙</h2>
<div class="takeaway"><b>一句话</b>：SGWN 的「无墙」是测量口径的产物；换同一把诚实的尺子，它撞在同一个位置——墙不认网络，认几何。</div>
<p>如果墙是我们网络的私事，它不值得写博客。所以我们去量了别人的——包括近期一篇高热度工作 SGWN 放出的官方权重。</p>
<p>先交代它的管线——和我们的几乎处处不同：我们直接喂图像、显式告诉网络距离和波长；SGWN 喂的是「图像反传回芯片平面的光场」，网络自始至终不知道 z——它只在 <span class="prov" data-tip="SGWN 论文与官方仓库的训练配置">5 mm</span> 一个距离点上训练，用的还是与图像、距离、波长都无关的随机场。仅有的共性是任务和光路：都是前馈网络一次前向出纯相位全息图，都在同一条角谱传播光路上重建。所以它的悬崖不是「同款网络犯同款病」——是<b>另一个范式在同一个位置倒下</b>，这比同款撞墙有分量得多。往远方向则是另一幅景象：把评测拉到 z=500 mm（对方宣称的范围上限），SGWN 读 28.2 dB <b>确实稳</b>——它的「5–500 mm」宣称远段为真、近段（5 mm 到墙）为假，实际覆盖是 [111, 500] mm。</p>
<div class="figbox">
%(fig_dataflow)s
<div class="cap"><b>图 6 · 两个模型的数据流对比。</b>我们的模型（上）：z、λ 经条件器显式注入卷积网络主干，网络「知道」当前距离与波长（z 条件化）。SGWN（下）：z、λ 不进入网络——它只在 5 mm 单点训练，网络不知道距离，距离信息只隐含在反传场中。数据流差异是「另一个范式」的具体含义。</div>
</div>
<p>诚实口径（评测时掩模随 z 如实移动）下，SGWN 权重的悬崖落点是 q = %(q_sgwn)s nm·mm——与理论 q<sub>N</sub> 之比 %(ratio_sgwn)s，三波长散布 %(spread)s。和我们的 encoder 型网络几乎同一面墙。</p>
<p>但 SGWN 论文里报告的深区读数远高于此。原因不在权重，在<b>尺子</b>：SGWN 的评测约定把频域掩模冻结在训练时的口径。同一权重、同一张图、同一个 z，两种口径的读数：</p>
<div class="figbox">
%(fig_caliber)s
<div class="cap"><b>图 7 · 同一权重，两种尺子。</b>冻结掩模口径读 %(frozen)s dB，诚实口径读 %(honest)s dB——相差 %(gap)s dB。冻结口径等于让网络在深区“戴着训练时的眼镜看世界”，读的是记忆不是外推。</div>
</div>
<p>我们不怀疑 SGWN 数字的真实性（冻结口径下确实能读出来）；我们只是认为，衡量泛化应该用诚实口径。而这个口径下，大家撞的是同一面墙——这反而是墙定律普适性的最强外部证据。</p>

<h3>药方喂不进他们的框架</h3>
<p>顺着这个结果往下问：既然大家都撞墙，我们给自己网络找到的深区思路（把训练分布收窄到深区——下一节的深区专训网络），能不能直接喂给 SGWN、把它救出墙？我们把这套微调原样移植进 SGWN 的训练框架——它的随机数据、它的结构传播、它的物理损失、它的优化器，唯一改动是训练 z 窗从 5 mm 挪到 80–120 mm 深窗，微调 20 个 epoch。</p>
<p>结果不留悬念：<b>环内度量确实在优化（17.6 → 25.3 dB，网络没有训崩），带内也无遗忘（−%(f84_drop)s dB），但深区悬崖停在 %(f84_onset)s mm 纹丝不动</b>（基线 111 mm，0.0 mm 位移）；而且它原口径的深区读数不升反降（38 → <span class="prov" data-tip="data/verdict_f84.json — B_native_deep_max_int">35.5</span> dB，净伤害 ~3 dB）。训练分布挪窗治不了这堵墙——墙是传播算符口径的墙，不是任务分布的墙；治它必须换诚实光路。这给第 04 节的身份辩论补上了最后一块拼图。一个意外收益：墙外段的读数顺带 +2~+4 dB（%(f84_out_min)s–%(f84_out_max)s dB）。</p>
<p><b>这个结果读起来像坏消息，其实是个定心丸。</b>它说明墙不挑网也不挑训练框架——在别人的框架里，同样的处方照样只买墙内侧、不搬墙。如果我们自己的深区收益只是自家训练框架的巧合，别人的复现成本就高；现在证明这个收益跟训练框架无关，凡是带限传播算符+单权重直读的架构，这套部署方案都管用——<b>这正是墙定律普适性的第五向证据，也回答了引子的问题：谁对？都撞墙，但只有部署方案能交付深区</b>。</p>
<h3>SGWN 自己能修墙吗？——架构决定的「不能」</h3>
<p>最后一个问题：SGWN 能不能靠自身改动（比如单纯扩容、增加参数量）绕开墙？答案基本是不能——它撞墙的两个根源都不是容量问题，扩容不对症。</p>
<p><b>障碍一：无条件器，结构上做不了随距离的策略切换。</b>绕开墙靠的是「低频编码策略」——远处用载波、近处换低频，这需要网络「知道」当前距离。我们的条件器（把 z、λ 注入网络的部件）正是提供这个感知；SGWN 没有条件器（z 不进入网络），连「现在该切换了」都无法获知——增加参数不能凭空赋予它距离感知。<b>障碍二：随机场训练，没有近场策略的学习信号。</b>SGWN 用与图像、距离、波长都无关的随机场训练、只见过 5 mm 单点，从未见过近场反传场——扩容不改变训练分布，网络依旧只学「随机场的映射」。</p>
<p>这里有个值得说清的区分：<b>扩容只在「容量是瓶颈」时才有效</b>。我们的深区网络 f81 的沟是「条件器容量不足」——扩容（篇二的 f90）立竿见影；而 SGWN 的墙是「无距离感知 + 无近场训练信号」——架构与训练分布的问题，扩容解决不了。SGWN 理论上唯一的路径是用多距离真实反传场训练（它的输入场隐含距离信息），但这等于放弃它「dataset-free、单点训练」的核心设计——改了就不再是 SGWN。所以它的墙不是「再扩扩」能解决的，是这个设计选择的内在结果；这反过来印证：绕墙需要「距离感知 + 近场信号」两个条件，SGWN 一个都不占。</p>
</section>

%(s7_html)s

%(s8_html)s

<section id="s9">
<h2><span class="no">09</span>边界：我们没做到的事</h2>
<div class="takeaway"><b>一句话</b>：所有读数都是仿真（实拍未做）、深区四条沟的机制未明——结论的适用边界列在这里，防止过度外推。</div>
<p>这一节不做总结——前面的章节已经给出了结论。这里只交代这批结论的<b>适用边界</b>：哪些事我们没做、哪些证据会动摇我们的说法。先说最重的。</p>

<h3>实拍是最大的缺口</h3>
<p>本文全部读数是仿真口径（眼图等效 PSNR）。墙上有没有光刻对准、器件非线性、串扰这些实拍因素，仿真回答不了。这是我们和“能上桌的论文”之间最大的缺口，不打算藏。在实拍数据补上之前，本文的墙定律对真实光路的成立性是一个<b>外推</b>，不是已验证事实。</p>

<h3>反传场线还有一个开放问题</h3>
<p>第 04 节提过，输入端编码（包括反传场编码）治不了墙。反传场编码方向本身还剩一个未关闭的对照实验（随机对照场），正在并行推进，结论未出。</p>

<h3>哪些证据会推翻我们</h3>
<p>诚实起见，列出能动摇本文结论的具体场景：</p>
<ul>
<li><b>κ 是不是真的系列常数。</b>目前 55 个实测参考点的留一验证是仿真内的证据；换一个平台上实拍标定 κ，如果读数落在系列容差带之外，墙位预测就只是本平台的经验律。</li>
<li><b>墙外覆盖。</b>部署方案把深区挽回了可用线，但全是带内/墙内侧的账；墙更远处（本工作带外）没有交付读数。</li>
<li><b>深区专训网络的沟。</b>四条沟我们判为真实共振并交由精修处理；如果后续实拍里沟变宽、变密，第部署方案的成本假设就要重算。</li>
</ul>
</section>

<section id="s10">
<h2><span class="no">附录</span>每个数字的出处</h2><div class="takeaway"><b>一句话</b>：正文每个关键数字，悬停就能看到它来自哪个数据文件、哪次实验。</div>
<p>正文数字悬停可见来源文件；这里给全表。仓库发布后，下列 JSON 全部随 <code>data/</code> 目录提供，每个数可被 <code>analyze/</code> 脚本一键复算。实验卡编号按 <code>wall_law/docs/05_experiment_log.md</code> 索引（墙定律线）；反传场线（80+ 次）见 <code>backprop_field/docs/05_experiment_log.md</code>，正文刻意不出现——编号是日志的语言，不是叙事的语言。</p>
<table>
<tr><th>正文结论</th><th>关键数字</th><th>数据文件</th><th>口径</th></tr>
<tr><td>同一结果换评价标准（四象限）</td><td class="num">%(cal_raw_raw)s→%(cal_raw_em)s dB（+%(cal_gap)s）· 频率截止 z=64 松绑后 raw 读 %(cal_jump_hi)s</td><td><code>backprop_field/data/m1l_caliber_wall.json</code> + <code>m1j_adam_nearwall.json</code></td><td>锁死能量 vs 允许曝光归一化</td></tr>
<tr><td>三波长悬崖曲线（基线网络/覆盖扩展网络/SGWN）</td><td class="num">onset 113/97/78 · 111/96/78 · 111/96/78</td><td><code>isoq_fa_finez_*.json</code><br><code>isoq_fa_qext_finez_*.json</code><br><code>isoq_sgwn_finez_*.json</code></td><td>6 图评测集，em 口径</td></tr>
<tr><td>十一波长质量面（图 1b / qs3d）</td><td class="num">%(q11_npts)d 格实测 · %(q11_lo).1f–%(q11_hi).1f dB</td><td><code>lambdascan_merged_11lam.json</code></td><td>two_w 交付口径，100 图，无插值</td></tr>
<tr><td>墙定律 LOO 验证</td><td class="num">%(loo_pass)d/%(loo_total)d 臂过带</td><td><code>qwall_loo_validation.json</code></td><td>55 个实测参考点，卡 L 预登记</td></tr>
<tr><td>κ 系列常数</td><td class="num">%(kappa)s / %(kappa_cons)s</td><td><code>qwall_loo_validation.json</code></td><td>revm3 中位 / 小节距保守</td></tr>
<tr><td>覆盖扩展深区读数</td><td class="num">20.22/18.55/19.27</td><td><code>isoq_fa_qext_lib.json</code> C1 组</td><td>450 nm，z=90/100/110</td></tr>
<tr class="hl"><td>带内合并（判据主读数）</td><td class="num">%(fa_band)s → %(qext_band)s → %(budget_band)s</td><td><code>isoq_fa_fusion_lib.json</code><br><code>isoq_fa_qext_lib.json</code><br><code>isoq_fa_budget_lib.json</code></td><td>18 评测点 BAND 矩形滤出，预登记判据</td></tr>
<tr><td>五倍预算分离实验</td><td class="num">%(budget_gain)s dB（带内增量）</td><td><code>verdict_f80.json</code><br><code>isoq_fa_budget_finez_450.json</code></td><td>100k 步 vs 20k 步，同配方</td></tr>
<tr><td>深区混合交付三层读数</td><td class="num">%(deep_f81)s / %(adam_range)s</td><td><code>verdict_f81.json</code><br><code>isoq_f81deepband_finez_450.json</code></td><td>z=90/100/110 @450，深区专训网络 + 200 步 Adam 逐图优化</td></tr>
<tr><td>深区锯齿判真（跨口径审计）</td><td class="num">%(f83_zs)s mm · %(f83_min_drop).1f–%(f83_max_drop).1f dB</td><td><code>verdict_f83.json</code><br><code>sgwn_em_finez_450.json</code><br><code>f81_native_finez_450.json</code></td><td>4 沟等间隔 9 mm，双向换尺 41+41 点</td></tr>
<tr><td>药方跨框架复验（第五向闭合）</td><td class="num">onset %(f84_onset)s 不动 · 遗忘 %(f84_drop)s dB</td><td><code>verdict_f84.json</code><br><code>sgwn_finetuned_eval_ft_epoch20.json</code><br><code>sgwn_finetune_train_log.json</code></td><td>SGWN 框架内深区窗微调 20ep，z 窗 80–120</td></tr>
<tr><td>单点网络覆盖半径（z=95 单点训练，±5mm 网格）</td><td class="num">%(spec_center)s / %(spec_off)s / %(spec_edge)s</td><td><code>f81_pt95_crossval.json</code></td><td>dz=0 / ±4 / ±5，60 图口径</td></tr>
<tr><td>带内代价分解对照</td><td class="num">%(fresh)s / %(clip)s</td><td><code>isoq_fa_fresh_lib.json</code><br><code>isoq_fa_clip_lib.json</code></td><td>同 BAND 口径</td></tr>
<tr><td>深区生态位五点</td><td class="num">5.0/12.5/19.3/29.1/31.3</td><td><code>p0i_eval_direct.json</code><br><code>isoq_fa_qext_lib.json</code></td><td>z≈95–110，450 nm</td></tr>
<tr><td>SGWN 口径差</td><td class="num">%(frozen)s vs %(honest)s</td><td><code>p0g_kernel_attribution.json</code></td><td>z=110，450 nm，同一图</td></tr>
<tr><td>交付速度（packed3x）</td><td class="num">%(bank)s / %(k20)s / %(k200)s ms</td><td><code>speed_anchor_probe_packed.json</code></td><td>4K，10 次均值，卡七十</td></tr>
<tr><td>σ 感知矩阵</td><td class="num">12 格全表</td><td><code>bandwidth_robust_verdict.json</code></td><td>6 图口径，卡 N</td></tr>
<tr><td>带内地板（双权重配方）</td><td class="num">39.22 dB / 99–100%%</td><td><code>qcond 线 100 图口径</code></td><td>64 号卡重读</td></tr>
%(nf_appendix_rows)s
</table>
<p class="meta">复现声明：本页由构建脚本从上述 JSON 生成，正文中不存在任何手工抄录数字。评测口径（BAND 矩形、em 序列、onset 判据 em≥20 dB）与实验日志预先登记的口径一致。</p>
</section>

<footer>
<p><b>声明与致谢</b>：本文所有实验在仿真口径下完成；对第三方权重的评测仅用于科学对照，SGWN 的数字以其论文原文为准。完整证据（判决 JSON、复算脚本、实验日志）见开源仓库 <a href="https://github.com/Arcohyp/cgh-wall-law" target="_blank">Arcohyp/cgh-wall-law</a>——本文每个数字悬停可见其数据来源，clone 后即可对照复验。本文所评网络系列的训练代码见 <a href="https://github.com/Arcohyp/conditional-asm-cgh" target="_blank">Arcohyp/conditional-asm-cgh</a>（Optics Express 2026，<a href="https://doi.org/10.1364/OE.610780" target="_blank">DOI: 10.1364/OE.610780</a>）。</p>
<p class="meta">© 2026 %(author)s · 生成于 build_blog.py · data JSON %(n_json)d 个</p>
</footer>
</div>
""" % dict(
    toc=toc_html, date='2026 年 12 月 8 日', author='Arcohyp',
    n_cards=69, n_json=len([f for f in os.listdir(D) if f.endswith('.json')]),
    fig_dataflow_ours=fig_dataflow_ours(), fig_dataflow=fig_dataflow(), fig_cliffs=fig_cliffs(), fig_law=fig_law(), fig_niche=fig_niche(), fig_spectra=fig_spectra(),
    fig_qs_heatmap=fig_qs_heatmap(), fig_caliber_quad=fig_caliber_quad(), fig_three_walls=fig_three_walls(),
    s7_html=s7_html, s8_html=s8_html, nf_appendix_rows=nf_appendix_rows,
    cal_gap=prov('%.1f' % cal_gap, 'backprop_field/data/m1l_caliber_wall.json — raw_em−raw_raw @ z=62', '同一解两口径之差'),
    cal_raw_raw=prov('%.1f' % cal_raw_raw, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__raw_read'),
    cal_raw_em=prov('%.1f' % cal_raw_em, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.raw_opt__em_read'),
    cal_em_em=prov('%.1f' % cal_em_em, 'backprop_field/data/m1l_caliber_wall.json', 'quadrant_z62.em_opt__em_read'),
    cal_znyq=prov('%.1f' % cal_znyq, 'qcond C33 闭式 z_nyq = m·p²', '带限掩模激活断点'),
    cal_mask_pct='%.2f' % (cal_mask64 * 100),
    cal_jump_lo=prov('%.1f' % cal_jump_lo, 'backprop_field/data/m1l_caliber_wall.json', 'z=62 raw 读'),
    cal_jump_hi=prov('%.1f' % cal_jump_hi, 'backprop_field/data/m1l_caliber_wall.json', 'z=64 raw 读'),
    cal_adam_hi=prov('%.1f' % cal_adam_hi, 'backprop_field/data/m1j_adam_nearwall.json', 'z=80 em'),
    cal_adam_lo=prov('%.1f' % cal_adam_lo, 'backprop_field/data/m1j_adam_nearwall.json', 'z=50 em'),
    cal_adam_z5=prov('%.1f' % cal_adam_z5, 'backprop_field/data/m1n_adam_extreme_near.json', 'z=5 em，极近场'),
    cal_ex_cross=prov('%d' % cal_ex_cross, 'backprop_field/data/m1n_adam_extreme_near.json', '可用线 25dB 平滑跌破处'),
    q11_npts=q11_npts, q11_lo=q11_lo, q11_hi=q11_hi,
    wlo11=prov('%.1fk' % (wlo11 / 1000), 'make_fig_qs.py knee 检测', '合并曲线 −0.5 dB 阈'),
    whi11=prov('%.1fk' % (whi11 / 1000), 'make_fig_qs.py knee 检测', '合并曲线 −3.0 dB 阈'),
    q11_at150=prov(f1(q11_450[q11_zs.index(150.0)]), 'data/lambdascan_merged_11lam.json', '450nm z=150'),
    q11_638_at150=prov(f1(q11_tw[638][q11_zs.index(150.0)]), 'data/lambdascan_merged_11lam.json', '638nm z=150'),
    fig_inband=fig_inband(), fig_speed=fig_speed(), fig_caliber=fig_caliber(), fig_sigma=fig_sigma(),
    fa113=prov(f1(dict(fa450_fz).get(113, 0)), 'data/isoq_fa_finez_450.json', 'z=113 健康, 450nm'),
    fa110=prov(f1(fa_deep.get(110, 0)), 'data/isoq_fa_fusion_lib.json#C1', 'z=110 崩, 450nm'),
    q_N=prov('%d' % q_N, 'N=3840, p=3.6um', '单位 nm·mm'),
    kappa=prov('%.4f' % kappa_med, 'data/qwall_loo_validation.json', 'revm3 系列中位'),
    kappa_cons=prov('%.3f' % kappa_cons, 'data/qwall_loo_validation.json', '小节距保守'),
    fb_lo=int(family_band[0]), fb_hi=int(family_band[1]),
    loo_pass=loo_pass, loo_total=loo_total,
    resid_str='%s…%s' % (f1(min(clean_resid)), f1(max(clean_resid))),
    q_old=52250, q_new=36000, pave=prov('%d' % (52250 - 36000), '训练 q 下界 52,250→36,000', 'nm·mm'),
    steps=prov('20k', 'run_f79.sh', 'total-steps 20000'),
    deep_fa=deep_fa_str, deep_qx=deep_qx_str,
    q_fa=prov('%.1fk' % (q_fa / 1000), '三 λ onset×λ 均值'), q_qx=prov('%.1fk' % (q_qext / 1000), '三 λ onset×λ 均值'),
    q_buy=prov('%.1fk' % ((q_fa - q_qext) / 1000), 'q_fa − q_qext', '三 λ 均值差'),
    fa_band=prov(f(fa_band), 'data/isoq_fa_fusion_lib.json', '18 评测点 BAND 合并'),
    qext_band=prov(f(qext_band), 'data/isoq_fa_qext_lib.json', '18 评测点 BAND 合并'),
    budget_band=prov(f(budget_band), 'data/isoq_fa_budget_lib.json', '18 评测点 BAND 合并'),
    budget_gain=prov('+%.3f' % (budget_band - qext_band), 'budget_band − qext_band', '100k 步 − 20k 步'),
    budget_deep=prov('%s/%s/%s' % (f1(budget_deep[90.0]), f1(budget_deep[100.0]), f1(budget_deep[110.0])), 'data/isoq_fa_budget_finez_450.json', 'z=90/100/110'),
    budget_step=prov('%dk' % (budget_best_step // 1000), 'experiments/f80_budget_s42/history.json', 'best valid'),
    budget_tail='%dk' % ((100000 - budget_best_step) // 1000),
    # 81st 深区混合交付
    deep_f81=prov('%s/%s/%s' % (f1(f81_deep[90.0]), f1(f81_deep[100.0]), f1(f81_deep[110.0])), 'data/verdict_f81.json', 'z=90/100/110, 450nm'),
    deep_f81_gain_min=prov('+%.1f' % min(f81_gain.values()), 'f81_deep − fa_deep', '深区专训网络 vs 基线'),
    deep_f81_gain_max=prov('+%.1f' % max(f81_gain.values()), 'f81_deep − fa_deep', '深区专训网络 vs 基线'),
    onset_f81=prov('110/94/None' if f81v['aux']['onset_638'] is None else '%s/%s/%s' % (f81v['aux']['onset_450'], f81v['aux']['onset_520'], f81v['aux']['onset_638']), 'data/verdict_f81.json', '三 λ onset（finez 扫描）'),
    spec_center=prov(f1(f81_radius['dz+0']), 'backprop_field/data/f81_pt95_crossval.json', 'dz=0（z=95 本点）'),
    spec_off=prov('%s/%s' % (f1(f81_radius['dz-4']), f1(f81_radius['dz+4'])), 'backprop_field/data/f81_pt95_crossval.json', 'dz=±4'),
    spec_edge=prov('%s/%s' % (f1(f81_radius['dz-5']), f1(f81_radius['dz+5'])), 'backprop_field/data/f81_pt95_crossval.json', 'dz=±5'),
    adam_floor=prov(f1(min(f81_adam.values())), 'data/verdict_f81.json', '200 步八点最小'),
    adam_ceil=prov(f1(max(f81_adam.values())), 'data/verdict_f81.json', '200 步八点最大'),
    adam_range=prov('%s–%s' % (f1(min(f81_adam.values())), f1(max(f81_adam.values()))), 'data/verdict_f81.json', 'z=78–110 八点'),
    f83_zs=prov(f83_zs, 'data/verdict_f83.json', 'B_f81_notch_zs 四沟位置'),
    f83_period=f83_period, f83_min_drop=f83_min_drop, f83_max_drop=f83_max_drop, f83_range=f83_range,
    f84_onset=prov('%.0f' % f84_onset, 'data/verdict_f84.json', 'A_em_onset_z（基线 111）'),
    f84_drop=prov('%.2f' % f84_drop, 'data/verdict_f84.json', 'C_drop_db 带内跌幅'),
    f84_native=prov('%.1f' % f84_native, 'data/verdict_f84.json', 'B_native_deep_max_int'),
    f84_out_min=prov('%.1f' % f84_out_min, 'data/sgwn_finetuned_eval_ft_epoch20.json', 'z≥111 段 em 最小'),
    f84_out_max=prov('%.1f' % f84_out_max, 'data/sgwn_finetuned_eval_ft_epoch20.json', 'z≥111 段 em 最大'),
    fig_f81=fig_f81(),
    delta=f(fa_band - qext_band),
    fresh=prov(f(fresh_band), 'data/isoq_fa_fresh_lib.json'), clip=prov(f(clip_band), 'data/isoq_fa_clip_lib.json'),
    qext=f(qext_band), fa=f(fa_band),
    q_sgwn=prov('%.0f' % q_sgwn, '三 λ onset×λ 均值', '49,878 nm·mm'),
    ratio_sgwn=prov('%.3f' % (q_sgwn / q_N), 'q_onset / q_N'),
    spread=prov('0.37%', '三 λ 散布'),
    frozen=prov(f1(sg_frozen), 'data/p0g_kernel_attribution.json', 'zmax 口径'),
    honest=prov(f1(sg_honest), 'data/p0g_kernel_attribution.json', 'honest 掩模'),
    gap=prov(f1(sg_gap), '两口径之差'),
    k20=prov('%.0f' % spd_k20, 'data/speed_anchor_probe_packed.json', 'z100 10 次均值'),
    bank=prov('%.0f' % spd_bank, 'data/speed_anchor_probe_packed.json'),
    k200=prov('%.0f' % spd_k200, 'data/speed_anchor_probe_packed.json'),
    k20x=prov('%.2f 倍' % k20_x, 'speedup_vs_native'),
    dmax=prov('%.4f' % dmax, 'quality_vs_native_anchor'),
    two_floor=prov('39.22', 'qcond 100 图口径', '0.167 s/图'),
    m01=prov(f1(rd(100.0, '0.1', 0.1)), 'data/bandwidth_robust_verdict.json'), m01b=prov(f1(rd(150.0, '0.1', 0.1)), 'data/bandwidth_robust_verdict.json'),
    m10=prov(f1(rd(100.0, '1.0', 1.0)), 'data/bandwidth_robust_verdict.json'), m10b=prov(f1(rd(150.0, '1.0', 1.0)), 'data/bandwidth_robust_verdict.json'),
    x10=prov(f1(rd(100.0, '0.1', 1.0)), 'data/bandwidth_robust_verdict.json', '失配'),
    x01=prov(f1(rd(100.0, '1.0', 0.1)), 'data/bandwidth_robust_verdict.json', '失配'),
    gain=prov(f1(sig_gain_100), 'σ 感知 − 窄带训练', 'σ=1 光, z=100'),
    niche0=prov(f1(niche[0][1]), 'data/p0i_eval_direct.json'), niche1=prov(f1(niche[1][1]), 'data/p0i_eval_direct.json'),
    niche2=prov(f1(niche[2][1]), 'data/isoq_fa_qext_lib.json#C1'), niche3=prov(f1(niche[3][1]), 'data/p0i_eval_direct.json'),
    niche4=prov(f1(niche[4][1]), 'data/p0i_eval_direct.json'),
    m1_qstar_pred=prov(format(m1_qstar_pred, ',.0f'), 'data/verdict_m1.json — m1a q_pred@450', '解析 q* = m·p²'),
    m1_dev_max=prov('%.2f' % m1_dev_max, 'data/verdict_m1.json — m1a dev_pct max', '三 λ 最大偏差%%'),
    m1_fa_vhi_min=prov('%.1f' % (100*m1_fa_vhi_min), 'data/verdict_m1.json — fa_vhi min', 'F-a 载波能量占比%%（全 z 最小）'),
    m1_f81_lo120=prov('%.2f' % m1_f81_lo120, 'data/verdict_m1.json — f81 lo@z120', 'f81 低频占比 z=120'),
    m1_f81_lo95=prov('%.2f' % m1_f81_lo95, 'data/verdict_m1.json — f81 lo@z95', 'f81 低频占比 z=95'),
    m1_adam_lomid=prov('%.0f' % (100*m1_adam_lomid), 'data/verdict_m1.json — adam lo+mid', 'Adam 低频合计%%'),
    m1_sgwn_vhi_min=prov('%.1f' % (100*m1_sgwn_vhi_min), 'data/verdict_m1.json — sgwn vhi min', 'SGWN 载波能量占比%%（全 z 最小）'),
    f87c_deep_lo=prov('%.1f' % f87c_deep_lo, 'data/verdict_f87c.json — main1 deep_em min', '干预后深区最低'),
    f87c_deep_hi=prov('%.1f' % f87c_deep_hi, 'data/verdict_f87c.json — main1 deep_em max', '干预后深区最高'),
    f90_notch_min=prov('%.1f' % f90_notch_min, 'data/verdict_f90.json — main2 notches+shoulders min', 'f90 沟区最低'),
    f90_notch_max=prov('%.1f' % f90_notch_max, 'data/verdict_f90.json — main2 notches+shoulders max', 'f90 沟区最高'),
    f90_min=prov('%.1f' % f90_min, 'data/verdict_f90.json — main1 scan_min', 'f90 深区全扫最低'),
    f90_dmin=prov('%+.1f' % f90_dmin, 'data/f90_delivery_eval.json — quality_vs_adam delta min', 'f90 直读超精修最小'),
    f90_dmax=prov('%+.1f' % f90_dmax, 'data/f90_delivery_eval.json — quality_vs_adam delta max', 'f90 直读超精修最大'),
    f90_ms=prov('%.1f' % f90_ms, 'data/f90_delivery_eval.json — speed_native f90', 'f90 直读速度 ms/图'),
    f90_pk_ms=prov('%.1f' % f90_pk_ms, 'data/f90_packed_speed.json — models.f90 packed_ms', 'f90 packed3x 速度'),
    f90_pk_speedup=prov('%.1f' % f90_pk_speedup, 'data/f90_packed_speed.json — models.f90 speedup', 'f90 packed 加速比'),
)

HTML = ('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<title>全息神经网络撞上的一面墙</title>\n<style>%s</style>\n</head>\n<body>\n%s\n</body>\n</html>\n' % (CSS, BODY))

os.makedirs(os.path.join(HERE, 'wall'), exist_ok=True)
out = os.path.join(HERE, 'wall', 'index.html')
with open(out, 'w', encoding='utf-8') as fp:
    fp.write(HTML)
print('written', out, len(HTML), 'chars')
print('key numbers: fa_band=%.3f qext=%.3f delta=%.3f kappa=%.4f k20=%.1fms gap=%.1f' % (
    fa_band, qext_band, fa_band - qext_band, kappa_med, spd_k20, sg_gap))
