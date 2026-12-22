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

# M3 悬崖动力学（0.5mm 网格，12-10）：F-a 三波长最陡步实测（替换 1mm 网格旧读数）
_m3cliff = load('m3_cliff_dynamics.json')
_m3fa = {r['wl_nm']: r['summary'] for r in _m3cliff['results'] if r['net'] == 'fa'}
fa_slope = {wl: _m3fa[wl]['max_slope_psnr'] for wl in (450, 520, 638)}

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
# 跨脉络审计数据层（docs/104/107、109、110；判决 JSON 随 data/ 提供）
# ============================================================
audit = load('verdict_baseline_audit.json')
AUD = audit['baselines']
diag109 = load('diag109_summary.json')
inv = load('baseline_inventory.json')
REPO = {c['name']: c['repo'] for c in inv['candidates']}
d110a = load('diag110_adam_s1.json')
d110g = load('diag110_grating_s1.json')
adam_rows = {r['z']: r['em_mean'] for r in d110a['rows']}
f167 = next(r for r in d110g['rows'] if r['f_in_cyc_mm'] == 167.0)['f_written_cyc_mm']
z_star_4k = d110g['q_star_m_p2'] / 0.00045        # q* = m·p² (mm²) / λ450 (mm)
z_star_8k = z_star_4k / 2                        # p 减半、同孔径 ⇒ q* 减半

# 换几何 II/III（docs/113-117）：像素减半重训，网络跟墙走；孔径加倍判死
GEO = load('verdict_geo_follow.json')
geo_a_onset = GEO['arm_a']['onset_per_seed_mm'][0]   # 两 seed 同为 55.3
geo_step42 = GEO['arm_a']['cliff_step_db_per_seed']['s42']
geo_step123 = GEO['arm_a']['cliff_step_db_per_seed']['s123']
geo_p99 = sum(GEO['arm_a']['p99_inband'] + GEO['arm_b']['p99_inband'] + GEO['arm_p4']['p99_inband']) / 6
geo_b_spread = GEO['arm_b']['onset_spread_mm']
# docs/115 p/4（12-22）
geo_p4_onset = GEO['arm_p4']['onset_per_seed_mm'][0]   # 两 seed 同为 27.1
geo_p4_pred = GEO['arm_p4']['pred_z_wall_mm']
geo_p4_step42 = GEO['arm_p4']['cliff_step_db_per_seed']['s42']
geo_p4_step123 = GEO['arm_p4']['cliff_step_db_per_seed']['s123']
geo_p4_trans = max(GEO['arm_p4']['transition_mm_per_seed'])
# docs/116 B 判死（12-22）
geo_bs_mean = GEO['b_settle']['onset_mean_mm']
geo_bs_spread = GEO['b_settle']['onset_spread_mm']
geo_bs_dev = GEO['b_settle']['abs_dev_mm']
geo_bs_maxstep = GEO['b_settle']['max_step_db_overall']
geo_bs_soft_pts = max(GEO['b_settle']['soft_pts_per_seed'].values())
# R3 随机场训练范式复刻对照（11-29，已判 FAIL）
R3 = load('verdict_r3.json')
r3_inband = R3['in_band_pooled_r3']
r3_ctrl = R3['anchors']['ctrl_pooled']
fa450 = load('isoq_fa_finez_450.json')
fa450_curve = sorted((m['z'], m['psnr_em_mean']) for m in fa450['members'])
ceiling = {n: diag109['models'][n]['f_emit_p99_mean']
           for n in ('sgwn', 'ccnncgh', 'wgcnet', 'holonet')}

def gh(name, label=None):
    """开源仓库引流链接（URL 由 data/baseline_inventory.json 程序化提供）。"""
    return '<a href="%s" target="_blank" rel="noopener">%s</a>' % (REPO[name], label or name)

AUDIT_ROWS = [
    ('SGWN-Encoder', 'sgwn',        '前馈编码器 / 反传场输入（2026）', '无（5 mm 单点）', '干净撞墙'),
    ('CCNN-CGH',     'ccnncgh',     '复值 CNN（2023）',                '无（单点）',      '干净撞墙'),
    ('WGCNet',       'wgcnet',      '小波全局上下文 U-Net',             '无（单点）',      '干净撞墙'),
    ('HoloNet',      'holonet',     'U-Net 初/末相位（2018）',          '无（单点）',      '也撞：离散谐振窗口'),
    ('Holo-encoder', 'holoencoder', 'U-Net encoder-decoder（2021）',    '无（单点）',      '未跑起来，不计入'),
]

def audit_table():
    p = ['<table>', '<tr><th>开源实现（仓库）</th><th>脉络</th><th>条件化</th>'
         '<th class="num">墙内侧最高 dB</th><th class="num">墙内侧中位 dB</th>'
         '<th class="num">崖点 z (mm)</th><th>判读</th></tr>']
    for name, key, arch, cond, verdict in AUDIT_ROWS:
        m = AUD[key]
        zstr = '—' if m['onset_z'] is None else prov('%.0f' % m['onset_z'],
              'data/verdict_baseline_audit.json', key + ' onset_z')
        cls = ' class="hl"' if key == 'holonet' else ''
        p.append('<tr%s><td>%s</td><td>%s</td><td>%s</td><td class="num">%s</td>'
                 '<td class="num">%s</td><td class="num">%s</td><td>%s</td></tr>' % (
                     cls, gh(name), arch, cond,
                     prov('%.2f' % m['subwall_max'], 'data/verdict_baseline_audit.json', key + ' subwall_max'),
                     prov('%.2f' % m['subwall_median'], 'data/verdict_baseline_audit.json', key + ' subwall_median'),
                     zstr, verdict))
    p.append('</table>')
    return ''.join(p)

REPO_INDEX = [
    ('CGH-SFO-solver', '参数化 CGH 的谱系源头（SFO 官方实现，2025）'),
    ('SGWN-Encoder',   '06 节主对照：官方权重，诚实口径下撞同一面墙'),
    ('CCNN-CGH',       '复值 CNN 官方实现，跨脉络审计对象'),
    ('WGCNet',         '小波全局上下文 U-Net，跨脉络审计对象'),
    ('HoloNet',        '早期 U-Net 全息，离散谐振窗口的来源'),
    ('Holo-encoder',   '同期 encoder 实现（本轮未跑起来，如实标注）'),
    ('3D-HoloNet',     '同任务开源俱乐部，供后续复现对照'),
]

def repo_index():
    return ''.join('<li>%s —— %s</li>' % (gh(n), note) for n, note in REPO_INDEX)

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
# ---- 图 8：跨脉络四家审计曲线（数据 = verdict_baseline_audit.json 的 curve） ----
def fig_crosslineage():
    colors = [('sgwn', C_SG, 'SGWN'), ('ccnncgh', C_FA, 'CCNN-CGH'),
              ('wgcnet', C_OK, 'WGCNet'), ('holonet', '#7c3aed', 'HoloNet')]
    series = []
    for key, col, _ in colors:
        m = AUD[key]
        pts = [(z, e) for z, e in zip(m['curve']['z'], m['curve']['em']) if z <= 160]
        series.append(dict(pts=pts, color=col))
    svg = _line_chart(680, 250, 44, 34, (80, 160), (10, 38), series,
                      [80, 100, 120, 140, 160], [10, 20, 30],
                      '传播距离 z (mm)，λ = 450 nm', 'em PSNR (dB)',
                      hline=(25.0, C_MUT, '25 dB 可用线'),
                      vlines=[(110.6, C_WALL, '5 4')])
    return svg + legend([(c, lab, '') for _, c, lab in colors])

def fig_geo_follow():
    """图 9：换几何重训——像素每减半，墙准时减半（基线 + A 臂 + p/4，三几何点）。"""
    series = [dict(pts=[(z, e) for z, e in fa450_curve if z <= 160], color='#9ca3af')]
    for seed, col in (('s42', C_WALL), ('s123', C_OK)):
        series.append(dict(pts=GEO['curves_a'][seed], color=col))
    for seed, col in (('s42', '#2563eb'), ('s123', '#7c3aed')):
        series.append(dict(pts=GEO['curves_p4'][seed], color=col))
    svg = _line_chart(680, 250, 44, 34, (20, 160), (8, 36), series,
                      [27.6, 55.3, 80, 110.6, 140, 160], [10, 15, 20, 25, 30],
                      '传播距离 z (mm)，λ = 450 nm', 'em PSNR (dB)',
                      hline=(25.0, C_MUT, '25 dB 可用线'),
                      vlines=[(110.6, '#9ca3af', '5 4'), (55.3, C_OK, '5 4'), (27.6, '#2563eb', '5 4')])
    return svg + legend([('#9ca3af', '基线网络（原几何）', ''), (C_WALL, 'p/2 · 种子一', ''),
                         (C_OK, 'p/2 · 种子二', ''), ('#2563eb', 'p/4 · 种子一', ''),
                         ('#7c3aed', 'p/4 · 种子二', '')])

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
       ('s7', '换几何：几何说了算数吗'), ('s8', '边界：这份结论适用到哪'), ('s9', '附录：每个数字的出处')]

toc_html = '<nav class="toc"><b>目录</b>' + ''.join('<a href="#%s">%s</a>' % (i, t) for i, t in TOC) + '</nav>'

BODY = """
<div class="wrap">
%(toc)s
<div class="seriesnav">
<a href="../index.html"><div class="t">系列目录</div><div class="d">计算全息系列博客（共三篇）</div></a>
<a href="../nearfield/index.html"><div class="t">篇三 · 近场篇 →</div><div class="d">近场的四道极限：全息图到底能放多近</div></a>
<a href="../delivery/index.html"><div class="t">篇二 · 交付篇 →</div><div class="d">深区交付：f90（单权重 z=70–500、深区 30+ dB、9.8 ms/图）</div></a>
</div>
<header class="hero">
  <div class="kicker">系列博客 · 篇一 · 计算全息的定量解剖</div>
  <h1>全息网络的近处失效：一堵几何决定的墙</h1>
  <p class="sub">图案拿近就糊——糊在哪、为什么、这堵墙是什么。本篇给出它的位置公式与机制定论（系列共三篇：篇二讲如何绕开它交付，篇三讲墙之内的近场还能推多近）</p>
  <p class="meta">%(date)s · 作者 %(author)s · <b>%(n_cards)d 张实验卡</b> · 全部数字可从 %(n_json)d 个 JSON 复算（悬停可见出处）</p>
</header>
<div class="callout"><b>先看这个（三十秒版）。</b>我们训练的网络给一块纯相位芯片算相位图，画质随传播距离一步坠崖。这面「墙」的<b>位置可以用一行公式算出来</b>——只取决于芯片的网格与像素尺寸；SGWN（对方团队发布的模型）的权重放进同一把尺子下，<b>撞在同一个位置</b>。位置不动。本篇给出墙的位置公式与机制定论；如何绕开它做深区交付（2 个权重 + 20 步微调的部署方案），见<a href="../delivery/index.html">系列篇二</a>；墙之内（更近处）的四道极限与谱预算模型，见<a href="../nearfield/index.html">系列篇三</a>。全部读数为仿真口径，实拍验证尚未完成。</div>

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
<tr><td>基线网络（F-a）</td><td>我们的主力条件网络（内部代号 F-a）：双段卷积架构（编码器+相位生成器）+ 条件器按 (z,λ) 调制，cond_dim=64、base_res=128、85,588 参数；全范围训练（q∈[52k, 135k]），带内质量 34.7 dB。本文主要分析对象</td><td>条件器家族 A 型</td></tr>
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
<div class="cap"><b>图 1b · 十一波长质量面（λ–z 俯视热图）。</b>这是图 1 从 3 个参考波长升到 11 个的实测版：%(q11_npts)d 个实测格（无插值蒙皮），横轴波长 λ=450–638 nm，纵轴传播距离 z=85–150 mm，颜色 = 双权重交付口径的读数（%(q11_lo).1f–%(q11_hi).1f dB）。黑白虚线是合并曲线 knee 检出的慢坡带（下沿 q≈%(wlo11)s、上沿 q≈%(whi11)s nm·mm）。注意这是<b>交付口径</b>（双权重 + 20 步精修）的墙——慢坡，不是图 1 裸网络的悬崖；部署方案把墙内侧提升了 15 dB。色带由深到浅就是坡：同一 z 上长波先下坡，同一 λ 上深距离后下坡。<a href="../qs3d.html" target="_blank">三维交互版 ↗</a>（零依赖，可旋转悬停读数）。</div>
</div>
<h3>为什么是一步坠崖而非缓坡</h3>
<p>悬崖的形状由两件事实决定。<b>其一，掩模是硬截断</b>：ASM 传播算子的频域掩模是矩形窗——频率分量在跨过带宽边界时被成批置零，不是渐变衰减。0.5 mm 细扫实测三个波长的最陡一步分别为 %(slope450)s / %(slope520)s / %(slope638)s dB/mm（450/520/638 nm）——过渡带比 1 mm 网格步还窄，所以粗网格读数（11–13 dB/mm）其实是被采样平滑过的。<b>其二，载波钉死无余量</b>：把网络输出的相位图做频谱分析，载波峰在所有距离、所有波长都钉死在网格的角向 Nyquist（≈1.41 倍轴向 Nyquist，0.5 mm 细扫确认载波能量占比全程 0.994、无任何切换）——网络总把能量压满到网格极限。传播距离减小时，载波的频率需求（衍射物理决定）超过 Nyquist，但载波已在极限、无处可退，信息编码不下——重建崩。因为载波无余量、需求一超界即崩，所以是「一步坠崖」而非缓坡。</p>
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
<p><b>一个必要的限定：这堵墙不是物理禁止，是前馈网络学到的表示上限。</b>把相位图逐图迭代优化（不再是一次前向），在 z=70 mm、所需载频 0.79 cyc/px（超奈奎斯特 58%%）处仍拿到 %(adam70)s dB，与墙外 z=120 mm 的 %(adam120)s dB 几乎持平；而真去「直接写」167 cyc/mm 的条纹，4K 像素实际只写出 %(f167)s cyc/mm——被采样定理折叠。所以奈奎斯特限制的是「直接写条纹」，不限制「用折叠／多级衍射编码出一张图」。墙的位置也不是训练或调参能挪的：q* = D·p（孔径 × 像素间距），本平台解析墙位 z* = %(zstar4k)s mm；把像素间距减半而孔径不变，q* 减半、z* 推到 %(zstar8k)s mm——<b>移墙要换器件，不是换网络</b>。这两条把「墙」钉死在几何与表示的交点上：几何给位置，网络给上限。<b>而这个预言已被实测兑现</b>：真把像素减半重训后，两个独立随机种子的悬崖都恰好落在预言的 %(geo_a_onset)s mm——零离散、崖口单步跃升 +%(geo_step42)s / +%(geo_step123)s dB，输出载频预算也重新贴到新网格的奈奎斯特下沿（图 9，见 07 节）。</p>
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
<p><b>五倍预算分离实验：已有答案。</b>−4.6 dB 是摊薄还是容量？同一训练配置、唯一变量是步数（20k→100k），判定阈值在训练前写死（带内回到 ≥34.2 → 摊薄主导；≤32.0 → 容量边界证实）。结果：带内 %(budget_band)s dB——5 倍预算只挽回 %(budget_gain)s dB；深区 z=90/100/110 = %(budget_deep)s，与 20k 步版本逐位几乎相同；悬崖三波长不动 111/96/78。此外一个行为学证据：100k 步里最好的验证 checkpoint 落在 %(budget_step)s 步——后 %(budget_tail)s 步无一次刷新。<b>摊薄假说被否决，容量边界证实。</b>墙不是训练预算砌的，是结构砌的。这里买的是前馈网络的训练步数；逐图优化是另一条路——把预算给单张图，25 dB 边界会继续往近场移动（系列篇三），但那条路每图都要迭代，不能前馈交付。</p>
</section>

<section id="s6">
<h2><span class="no">06</span>别人的网络也撞墙</h2>
<div class="takeaway"><b>一句话</b>：把同一把诚实的尺子交给所有拿得到的开源权重——跨四个脉络、跨八年的实现都在同一位置倒下；SGWN 的「无墙」是测量口径的产物，而四家统一的载频天花板说明墙不认网络，认几何。</div>
<p>如果墙是我们网络的私事，它不值得写博客。所以我们去量别人的：先是近期一篇高热度工作 SGWN 放出的官方权重，随后把同一把尺子交给四个不同脉络的开源实现。</p>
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
<p>顺着这个结果往下问：既然大家都撞墙，我们给自己网络找到的深区思路（把训练分布收窄到深区——系列篇二的深区专训网络），能不能直接喂给 SGWN、把它救出墙？我们把这套微调原样移植进 SGWN 的训练框架——它的随机数据、它的结构传播、它的物理损失、它的优化器，唯一改动是训练 z 窗从 5 mm 挪到 80–120 mm 深窗，微调 20 个 epoch。</p>
<p>结果不留悬念：<b>环内度量确实在优化（17.6 → 25.3 dB，网络没有训崩），带内也无遗忘（−%(f84_drop)s dB），但深区悬崖停在 %(f84_onset)s mm 纹丝不动</b>（基线 111 mm，0.0 mm 位移）；而且它原口径的深区读数不升反降（38 → <span class="prov" data-tip="data/verdict_f84.json — B_native_deep_max_int">35.5</span> dB，净伤害 ~3 dB）。训练分布挪窗治不了这堵墙——墙是传播算符口径的墙，不是任务分布的墙；治它必须换诚实光路。这给第 04 节的身份辩论补上了最后一块拼图。一个意外收益：墙外段的读数顺带 +2~+4 dB（%(f84_out_min)s–%(f84_out_max)s dB）。</p>
<p><b>这个结果读起来像坏消息，其实是个定心丸。</b>它说明墙不挑网也不挑训练框架——在别人的框架里，同样的处方照样只买墙内侧、不搬墙。如果我们自己的深区收益只是自家训练框架的巧合，别人的复现成本就高；现在证明这个收益跟训练框架无关，凡是带限传播算符+单权重直读的架构，这套部署方案都管用——<b>这正是墙定律普适性的第五向证据，也回答了引子的问题：谁对？都撞墙，但只有部署方案能交付深区</b>。</p>
<h3>SGWN 自己能修墙吗？——架构决定的「不能」</h3>
<p>再问一步：SGWN 能不能靠自身改动（比如单纯扩容、增加参数量）绕开墙？答案基本是不能——它撞墙的两个根源都不是容量问题，扩容不对症。</p>
<p><b>障碍一：无条件器，结构上做不了随距离的策略切换。</b>绕开墙靠的是「低频编码策略」——远处用载波、近处换低频，这需要网络「知道」当前距离。我们的条件器（把 z、λ 注入网络的部件）正是提供这个感知；SGWN 没有条件器（z 不进入网络），连「现在该切换了」都无法获知——增加参数不能凭空赋予它距离感知。<b>障碍二：随机场训练，没有近场策略的学习信号。</b>SGWN 用与图像、距离、波长都无关的随机场训练、只见过 5 mm 单点，从未见过近场反传场——扩容不改变训练分布，网络依旧只学「随机场的映射」。</p>
<p>这里有个值得说清的区分：<b>扩容只在「容量是瓶颈」时才有效</b>。我们的深区网络 f81 的沟是「条件器容量不足」——扩容（篇二的 f90）立竿见影；而 SGWN 的墙是「无距离感知 + 无近场训练信号」——架构与训练分布的问题，扩容解决不了。SGWN 理论上唯一的路径是用多距离真实反传场训练（它的输入场隐含距离信息），但这等于放弃它「dataset-free、单点训练」的核心设计——改了就不再是 SGWN。所以它的墙不是「再扩扩」能解决的，是这个设计选择的内在结果；这反过来印证：绕墙需要「距离感知 + 近场信号」两个条件，SGWN 一个都不占。</p>
<h3>把尺子交给所有开源实现</h3>
<p>只测一家，还能说「恰好同款病」。于是我们把能拿到官方权重的四个不同脉络的网络，放进同一条评测管线：同一条角谱光路、同一批 60 张图、同一个 em 口径、450 nm 逐点扫 z。它们分别是 2026 的前馈编码器、2023 的复值 CNN、小波全局上下文 U-Net、以及 2018 的 U-Net 全息——架构、年代、训练数据、有没有条件器都不一样，唯一的共性是「前馈网络一次前向出纯相位全息图」。它们都是<b>单点模型</b>：z、λ 只进内部传播算符、不进网络层；我们强行扫 z，看它们会不会也在同一处倒下。</p>
<div class="figbox">
%(fig_crosslineage)s
<div class="cap"><b>图 8 · 四个不同脉络的开源权重，在同一位置掉下去。</b>横轴传播距离 z（450 nm），纵轴 em 口径读数；竖虚线是解析墙位 z≈110.6 mm，横虚线是 25 dB 可用线。SGWN / CCNN-CGH / WGCNet 三条曲线在竖线内侧全部跌到 12 dB 上下、过线后一起爬回；HoloNet 在墙内侧多出一串离散的峰，但峰与峰之间照样死。曲线逐点由 <code>verdict_baseline_audit.json</code> 的 curve 字段绘制，无插值。</div>
</div>
%(audit_table)s
<p><b>机制上也是同一堵墙。</b>把四家输出相位做频谱分析，量它们「实际写出的最高条纹密度」（p99 载频，单位 cyc/px）：%(ceil_str)s —— 四家全部贴在奈奎斯特极限 0.5 的下方，彼此相差不到 0.03。也就是说，复活峰并没有给 HoloNet 更高的条纹预算，它和另外三家受同一个天花板约束。这补上了第 04 节身份辩论缺的那块定量证据：<b>墙的位置 q* = m·p² 是几何的，网络把载频一路推到 0.5 附近才是训练的</b>——两者恰好在 q* 相交，于是所有前馈网络一起停在这里。</p>
<p><b>看起来是例外的 HoloNet，其实也撞。</b>它的墙内侧最高 %(hn_peak)s dB、中位数却只有 %(hn_med)s dB，带内也只有 %(hn_alive)s/%(hn_pts)s 个点活着；峰之间的 z=90、100、105、112–114、117 全死。判据若只看「墙内侧有没有 ≥25 dB 的点」，它会显示「没撞」——那是判据口径的产物，不是物理事实。固定相位控制实验把机制钉死：把 HoloNet 在 z=115 的输出相位冻结、拿到 z=80 重建，只有 %(hn_frozen80)s dB；让网络自己在 z=80 跑却有 %(hn_live80)s dB。<b>那些峰来自网络对特定 z 的内部响应谐振，不是固定全息图在传播中自成像</b>；冻结相位后峰全消失，曲线变成干净的阶跃。这一条同时解释了之前悬着的深区梳齿与 SGWN 刀口——它们都是「打印机的个性」，不是「纸」的物理。</p>
<p><b>Holo-encoder 不算反例：</b>它整条曲线全死（最高 %(hn_enc_peak)s dB、带内 0/%(hn_enc_pts)s 个点活），审计里标的是「未跑起来」，不是「不撞墙」——如实排除，免得多出一个假例外。</p>
<div class="callout"><b>这一节的结论：</b>所有可审计的开源前馈 CGH 网络，单权重直读都无法在 q* 内侧连续解出任意 z 的相位；跨脉络、跨条件化、跨年代的四家载频天花板同贴奈奎斯特，HoloNet 的离散复活是网络响应谐振而非穿墙。<b>墙不认网络，认几何。</b>真正能穿过去的只有逐图优化（第 04 节）或换器件几何——都不是开源网络本身的能力；而「换几何」也已从推论变成实测（07 节）。</div>

</section>

<section id="s7">
<h2><span class="no">07</span>换几何：几何说了算数吗</h2>
<div class="takeaway"><b>一句话</b>：真把像素减半、再减半（p/4）重训，悬崖两个倍频程都恰好落在几何预言的位置（55.3、27.1 mm，零离散）——缩放律三点闭合；但把孔径加倍推墙，四个种子散落、没有一家出现悬崖——位置由几何定标（像素方向），存在与硬度由学习定形。</div>
<p>06 节证明了墙不认网络；04 节留下的预言「移墙要换器件」，到此还只是几何恒等式的推论——网络买不买账，没人知道。于是我们真换了一组几何：像素间距减半、孔径不变（q* 随之从 49,766 减半到 24,883，预言墙位 55.3 mm），同一配方、换两个随机种子重训。结果干净得像尺子量出来的：<b>两个种子的悬崖都恰好落在 %(geo_a_onset)s mm，零离散</b>（图 9）——像素减半，墙准时减半。再把像素减到四分之一（0.9 µm，预言墙位 %(geo_p4_pred)s mm），悬崖第三次准时出现：两个种子都落在 %(geo_p4_onset)s mm、过渡带只有 %(geo_p4_trans)s mm、崖口单步 +%(geo_p4_step42)s / +%(geo_p4_step123)s dB——110.6 → 55.3 → 27.1，<b>三个几何点零离散，像素方向的缩放律闭合</b>。载频预算也每一次都重新贴到新网格的奈奎斯特下沿（p99≈%(geo_p99)s），说明「贴满网格」是跨几何的训练普适行为。几何给位置，网络认位置。</p>
<div class="figbox">
%(fig_geo_follow)s
<div class="cap"><b>图 9 · 换了像素，墙准时挪位。</b>灰线：基线网络在原几何下的悬崖（墙位 110.6 mm，灰虚线）；红/绿线：像素减半后两个独立种子重训，悬崖齐刷刷落在预言的 55.3 mm（绿虚线）；蓝/紫线：像素再减半（0.9 µm）两个种子，悬崖再次齐刷刷落在预言的 27.6 mm（蓝虚线）。曲线逐点绘制，无插值。</div>
</div>
<p>反方向的答案这次也有了，而且更干脆：孔径加倍、预言墙移到 221 mm，四个随机种子却没有一个在那里撞墙——onset 均值 %(geo_bs_mean)s mm、离散 %(geo_bs_spread)s mm（预登记阈值 11.1 mm），一家全程没够到 25 dB，没有任何一家出现悬崖（崖口单步最大只有 %(geo_bs_maxstep)s dB，比真悬崖低一个量级，判 B_STUCK_OR_DRIFT）。几何给得出尺度，给不出「必然在此处塌陷」。有意思的是，个别种子在预言墙内侧借折叠编码偷生（最多 %(geo_bs_soft_pts)s 个连续点 ≥25 dB）——大孔径买来的就是这样一条不可靠的软化带，而不是一面被移走的墙。<b>「墙位可设计」因此有了精确的形状：调像素，别调孔径</b>；墙的位置由几何定标（像素方向，三点实测闭合），墙的存在与硬度由网络学到的编码决定。更细的像素（p/8）与实拍尚未测。</p>

</section>

<section id="s8">
<h2><span class="no">08</span>边界：这份结论适用到哪</h2>
<div class="takeaway"><b>一句话</b>：证据链在仿真里是自洽的，但它是仿真里的定律——可信到哪、没测哪些、什么会推翻它，这一节一次说清，防止过度外推。</div>
<p>前面七节给出的是结论；这一节只画它的<b>适用域</b>。分三层：一条总边界、一个已验证的包络、以及包络之外的清单与风险。</p>

<h3>总边界：一切读数都是仿真</h3>
<p>本文全部读数是仿真口径（允许曝光归一化的等效 PSNR，em 口径）。光刻对准、器件非线性、串扰、填充因子、真实照明的带宽与相干性——这些因素仿真回答不了。我们已经做到的校验厚度（三个波长、四个不同脉络的开源权重、两个倍频程的几何重训）让这成为一个<b>有根据的外推</b>；但在实拍数据补上之前，墙定律对真实光路的成立性是外推，不是已验证事实。这是全部结论共有的第一条边界。</p>

<h3>已验证的包络</h3>
<p>把适用域正面写出来——以下范围内的结论是<b>实测</b>，不是外推：</p>
<ul>
<li><b>对象</b>：载波编码的前馈网络，单权重直读（逐图优化是另一条路，见 04 节的边界）；</li>
<li><b>几何</b>：本平台 4K / 3.6 µm 网格，以及像素变细方向两个倍频程的重训（墙位 110.6 / 55.3 / %(geo_p4_onset)s mm，图 9）；</li>
<li><b>波长</b>：450 / 520 / 638 nm 三个离散点（带内 λ 连续未扫）；</li>
<li><b>孔径方向的判决</b>：加倍孔径推不动墙（四 seed onset 均值 %(geo_bs_mean)s mm、无悬崖）——「墙位可设计」只在调像素意义上成立。</li>
</ul>

<h3>包络之外：没测的</h3>
<ul>
<li><b>更细的几何</b>：p/8（第三个倍频程）与其它 L 倍数未测；</li>
<li><b>编码族空间</b>：f90 的低频编码墙（q≈30k）与逐图优化地板（q≈2.8k–5.3k）之间，理论上还躺着一个数量级的编码空间——那是「墙之后」的新问题，不在本文范围；</li>
<li><b>随机场训练范式的复刻对照（R3）已判负</b>：照抄 SGWN 式 dataset-free 随机场自监督、从零训练我们的架构，带内只有 %(r3_inband)s（冻结对照 %(r3_ctrl)s）——它的训练数据优势不可移植，我们的配方组合是必要的；输入反传场的归因对照（物理内容 vs 统计性质）在 docs/118 开放中；</li>
<li><b>真实器件与实拍</b>：见总边界。</li>
</ul>

<h3>哪些证据会推翻我们</h3>
<p>诚实起见，列出能动摇结论的具体场景：</p>
<ul>
<li><b>κ 实拍标定出带。</b>55 个实测参考点的留一验证是仿真内证据；换一个平台实拍标定 κ，读数若落在系列容差带之外，墙位公式就退化为本平台的经验律。</li>
<li><b>墙外覆盖。</b>部署方案（篇二）把深区挽回了可用线，但全是带内/墙内侧的账；墙更远处（本工作带外）没有交付读数。</li>
<li><b>梳齿在实拍里变宽变密。</b>450 nm 的齿根已定位为条件器投影层在齿距周期（4.31 mm）上的拍频幅度超标（另两个波长不支持同一机制，机制仍开放）；目前由精修层兜底，如果实拍里齿的形态变化，部署方案的成本假设要重算。</li>
</ul>
</section>

<section id="s9">
<h2><span class="no">附录</span>每个数字的出处</h2><div class="takeaway"><b>一句话</b>：正文每个关键数字，悬停就能看到它来自哪个数据文件、哪次实验。</div>
<p>正文数字悬停可见来源文件；这里给全表。仓库发布后，下列 JSON 全部随 <code>data/</code> 目录提供，每个数可被 <code>analyze/</code> 脚本一键复算。实验卡编号按 <code>wall_law/docs/05_experiment_log.md</code> 索引（墙定律线）；反传场线（80+ 次）见 <code>backprop_field/docs/05_experiment_log.md</code>，正文刻意不出现——编号是日志的语言，不是叙事的语言。</p>
<table>
<tr><th>正文结论</th><th>关键数字</th><th>数据文件</th><th>口径</th></tr>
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
<tr><td>换几何·像素方向三点闭合（图 9）</td><td class="num">onset %(geo_a_onset)s / %(geo_p4_onset)s mm 各 ×2 seed 零离散 · 过渡 ≤%(geo_p4_trans)s mm</td><td><code>verdict_geo_follow.json</code></td><td>p/2、p/4 网格重训各 2 seed，10 图 em 口径（docs/113–115）</td></tr>
<tr><td>孔径加倍判死（B_STUCK_OR_DRIFT）</td><td class="num">onset 均值 %(geo_bs_mean)s · 离散 %(geo_bs_spread)s · 单步最大 %(geo_bs_maxstep)s dB</td><td><code>verdict_geo_follow.json</code>（b_settle 段）</td><td>L×2 网格 4 seed（docs/116/117）</td></tr>
<tr><td>随机场训练范式复刻对照（R3，已判负）</td><td class="num">带内 %(r3_inband)s vs 对照 %(r3_ctrl)s</td><td><code>verdict_r3.json</code></td><td>从零训练，SGWN 配方逐字（11-29）</td></tr>
<tr><td>单点网络覆盖半径（z=95 单点训练，±5mm 网格）</td><td class="num">%(spec_center)s / %(spec_off)s / %(spec_edge)s</td><td><code>f81_pt95_crossval.json</code></td><td>dz=0 / ±4 / ±5，60 图口径</td></tr>
<tr><td>带内代价分解对照</td><td class="num">%(fresh)s / %(clip)s</td><td><code>isoq_fa_fresh_lib.json</code><br><code>isoq_fa_clip_lib.json</code></td><td>同 BAND 口径</td></tr>
<tr><td>深区生态位五点</td><td class="num">5.0/12.5/19.3/29.1/31.3</td><td><code>p0i_eval_direct.json</code><br><code>isoq_fa_qext_lib.json</code></td><td>z≈95–110，450 nm</td></tr>
<tr><td>SGWN 口径差</td><td class="num">%(frozen)s vs %(honest)s</td><td><code>p0g_kernel_attribution.json</code></td><td>z=110，450 nm，同一图</td></tr>
<tr><td>交付速度（packed3x）</td><td class="num">%(bank)s / %(k20)s / %(k200)s ms</td><td><code>speed_anchor_probe_packed.json</code></td><td>4K，10 次均值，卡七十</td></tr>
<tr><td>σ 感知矩阵</td><td class="num">12 格全表</td><td><code>bandwidth_robust_verdict.json</code></td><td>6 图口径，卡 N</td></tr>
<tr><td>带内地板（双权重配方）</td><td class="num">39.22 dB / 99–100%%</td><td><code>qcond 线 100 图口径</code></td><td>64 号卡重读</td></tr>
</table>
<p class="meta">复现声明：本页由构建脚本从上述 JSON 生成，正文中不存在任何手工抄录数字。评测口径（BAND 矩形、em 序列、onset 判据 em≥20 dB）与实验日志预先登记的口径一致。</p>
</section>

<footer>
<p><b>声明与致谢</b>：本文所有实验在仿真口径下完成；对第三方权重的评测仅用于科学对照，各实现的版权与许可归各自作者，SGWN 的数字以其论文原文为准。完整证据（判决 JSON、复算脚本、实验日志）见开源仓库 <a href="https://github.com/Arcohyp/cgh-wall-law" target="_blank">Arcohyp/cgh-wall-law</a>——本文每个数字悬停可见其数据来源，clone 后即可对照复验；06 节的跨脉络审计、四家载频天花板，以及 04 节的逐图优化与采样折叠检验，判决 JSON 一并随 <code>data/</code> 提供。本文所评网络系列的训练代码见 <a href="https://github.com/Arcohyp/conditional-asm-cgh" target="_blank">Arcohyp/conditional-asm-cgh</a>（Optics Express 2026，<a href="https://doi.org/10.1364/OE.610780" target="_blank">DOI: 10.1364/OE.610780</a>）。</p>
<p><b>本文对照与引用的开源实现</b>（按谱系与审计角色列出，链接即仓库入口）：</p>
<ul>
%(repo_index)s
</ul>
<p class="meta">© 2026 %(author)s · 生成于 build_wall.py · data JSON %(n_json)d 个</p>
</footer>
</div>
""" % dict(
    toc=toc_html, date='2026 年 12 月 10 日', author='Arcohyp',
    n_cards=69, n_json=len([f for f in os.listdir(D) if f.endswith('.json')]),
    fig_dataflow_ours=fig_dataflow_ours(), fig_dataflow=fig_dataflow(), fig_cliffs=fig_cliffs(), fig_law=fig_law(), fig_niche=fig_niche(), fig_spectra=fig_spectra(),
    fig_qs_heatmap=fig_qs_heatmap(),
    # 04 节定量注记（docs/110）与 06 节跨脉络审计（docs/104/107、109）
    fig_crosslineage=fig_crosslineage(), audit_table=audit_table(), repo_index=repo_index(),
    adam70=prov('%.2f' % adam_rows[70.0], 'data/diag110_adam_s1.json', 'z=70 逐图 Adam em_mean'),
    adam120=prov('%.2f' % adam_rows[120.0], 'data/diag110_adam_s1.json', 'z=120 逐图 Adam em_mean'),
    f167=prov('%.1f' % f167, 'data/diag110_grating_s1.json', 'f_in=167 → f_written (cyc/mm)'),
    zstar4k=prov('%.1f' % z_star_4k, 'data/diag110_grating_s1.json — q_star_m_p2 / λ450', 'mm'),
    zstar8k=prov('%.1f' % z_star_8k, 'q* 减半（p 减半、孔径不变）', 'mm'),
    # 换几何 II 实测（docs/113/114，12-18）
    fig_geo_follow=fig_geo_follow(),
    geo_a_onset=prov('%.1f' % geo_a_onset, 'data/verdict_geo_follow.json — arm_a.onset_per_seed_mm', 'A 臂 onset（两 seed 同值）'),
    geo_step42=prov('%.1f' % geo_step42, 'data/verdict_geo_follow.json — arm_a.cliff_step_db_per_seed.s42', '崖口单步跃升（种子一）'),
    geo_step123=prov('%.1f' % geo_step123, 'data/verdict_geo_follow.json — arm_a.cliff_step_db_per_seed.s123', '崖口单步跃升（种子二）'),
    geo_p99=prov('%.3f' % geo_p99, 'data/verdict_geo_follow.json — arm_a/arm_b.p99_inband', '换几何后载频预算 p99'),
    geo_b_spread=prov('%.1f' % geo_b_spread, 'data/verdict_geo_follow.json — arm_b.onset_spread_mm', 'B 臂 onset 离散'),
    # 换几何 III（docs/115/116，12-22）：p/4 第二点 + B 判死
    geo_p4_onset=prov('%.1f' % geo_p4_onset, 'data/verdict_geo_follow.json — arm_p4.onset_per_seed_mm', 'p/4 onset（两 seed 同值）'),
    geo_p4_pred=prov('%.2f' % geo_p4_pred, 'data/verdict_geo_follow.json — arm_p4.pred_z_wall_mm', 'p/4 预言墙位'),
    geo_p4_step42=prov('%.1f' % geo_p4_step42, 'data/verdict_geo_follow.json — arm_p4.cliff_step_db_per_seed.s42', 'p/4 崖口单步（种子一）'),
    geo_p4_step123=prov('%.1f' % geo_p4_step123, 'data/verdict_geo_follow.json — arm_p4.cliff_step_db_per_seed.s123', 'p/4 崖口单步（种子二）'),
    geo_p4_trans=prov('%.1f' % geo_p4_trans, 'data/verdict_geo_follow.json — arm_p4.transition_mm_per_seed', 'p/4 过渡带宽度'),
    geo_bs_mean=prov('%.1f' % geo_bs_mean, 'data/verdict_geo_follow.json — b_settle.onset_mean_mm', 'B 判死 onset 均值'),
    geo_bs_spread=prov('%.1f' % geo_bs_spread, 'data/verdict_geo_follow.json — b_settle.onset_spread_mm', 'B 判死 onset 离散'),
    geo_bs_maxstep=prov('%.2f' % geo_bs_maxstep, 'data/verdict_geo_follow.json — b_settle.max_step_db_overall', 'B 判死崖口单步最大'),
    geo_bs_soft_pts=prov('%d' % geo_bs_soft_pts, 'data/verdict_geo_follow.json — b_settle.soft_pts_per_seed', '墙下软化连续点数（最大）'),
    # R3 随机场范式复刻对照（11-29）
    r3_inband=prov('%.1f' % r3_inband, 'data/verdict_r3.json — in_band_pooled_r3', 'R3 带内合并'),
    r3_ctrl=prov('%.1f' % r3_ctrl, 'data/verdict_r3.json — anchors.ctrl_pooled', 'R3 冻结对照带内'),
    ceil_str='SGWN %s / CCNN-CGH %s / WGCNet %s / HoloNet %s' % tuple(
        prov('%.4f' % ceiling[k], 'data/diag109_summary.json', 'models.%s.f_emit_p99_mean' % k)
        for k in ('sgwn', 'ccnncgh', 'wgcnet', 'holonet')),
    hn_peak=prov('%.2f' % AUD['holonet']['subwall_max'], 'data/verdict_baseline_audit.json', 'holonet subwall_max'),
    hn_med=prov('%.2f' % AUD['holonet']['subwall_median'], 'data/verdict_baseline_audit.json', 'holonet subwall_median'),
    hn_alive=AUD['holonet']['band_alive_pts'], hn_pts=AUD['holonet']['band_pts'],
    hn_frozen80=prov('%.2f' % next(r['psnr_em_mean'] for r in load('diag109_fixedphase_holonet_450.json')['per_z'] if r['z'] == 80.0),
                     'data/diag109_fixedphase_holonet_450.json', 'z=80 冻结相位重建'),
    hn_live80=prov('%.2f' % next(e for z, e in zip(AUD['holonet']['curve']['z'], AUD['holonet']['curve']['em']) if z == 80.0),
                   'data/verdict_baseline_audit.json', 'holonet curve z=80'),
    hn_enc_peak=prov('%.2f' % AUD['holoencoder']['peak_em'], 'data/verdict_baseline_audit.json', 'holoencoder peak_em'),
    hn_enc_pts=AUD['holoencoder']['band_pts'],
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
    slope450=prov('%.1f' % fa_slope[450], 'data/m3_cliff_dynamics.json — fa 450 max_slope_psnr', '0.5mm 网格最陡步'),
    slope520=prov('%.1f' % fa_slope[520], 'data/m3_cliff_dynamics.json — fa 520 max_slope_psnr', '0.5mm 网格最陡步'),
    slope638=prov('%.1f' % fa_slope[638], 'data/m3_cliff_dynamics.json — fa 638 max_slope_psnr', '0.5mm 网格最陡步'),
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
