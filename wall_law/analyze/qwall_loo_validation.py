"""卡L 判决（五十七次，零 GPU）：三条几何定律的 LOO 留出盲验 + 诺模图。

预登记：docs/05 五十七次。臂清单与定标身份 = analyze/wall_evidence_inventory_raw.txt。
口径（预登记冻结）：
  墙位 = 曲线首越（升 z 方向首个 psnr_mean ≥ 标尺；nearscan 标尺 25 dB，
  算符闸门 30 dB）；无越界者用「夹逼」（末个不达标 z）标注，不入判据池。
  κ = q_wall/(m·pitch²)（q = λ·z，单位 mm²）。
  LOO：κ̂_(-i) = 其余池臂 κ 中位数；容差 = max(该臂网格档, 2%·z)。
  家族带（4K 器件支）q ∈ [56,250, 57,420] nm·mm（C4/C5）。
  判据① 干净留出臂（s43/s44 复测、np18、m1920）全过 ⇒ 成立；
  ② 污染臂（曾入 C4 带读数/P1 支持，未入 1.135 拟合）落家族带 ±1 网格档；
  ③ 窗口支（twin 族 κ_twin + c=q/q_lo）与 Nyquist 支（算符 onset vs z_nyq）；
  ④ 例外族（SFO 原版、C24 wrapper）如实分档，不入 ①–③。
产物 data/qwall_loo_validation.json + figures/fig_wall_nomogram.png。
"""
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

N_STD, M_STD = 2160, 3840
FAMILY_BAND_Q = (56250.0, 57420.0)          # nm·mm, C4/C5 rev_m3 家族带
TWIN_PREFIXES = ('nearscan_c_attr', 'nearscan_f1', 'nearscan_f2',
                 'nearscan_sfo', 'nearscan_f5')
RECORD_ONLY = ('nearscan_ctrl',)
# 污染臂（进过 C2/C4/C5 墙位读数或 P1 支持；未入 1.135 系数拟合）
CONTAMINATED = {
    'nearscan_m3_green', 'nearscan_m3_red',
    'nearscan_third_green', 'nearscan_third_red',
    'nearscan_base_causal_z100base_blue', 'nearscan_base_causal_z100base_green',
    'nearscan_base_causal_z100base_red',
    'nearscan_fromscratch_freq_s42_blue', 'nearscan_fromscratch_freq_s42_green',
    'nearscan_fromscratch_freq_s42_red',
    'nearscan_f4_farwin_blue', 'nearscan_f4_farwin_green', 'nearscan_f4_farwin_red',
    'nearscan_a3_rev_m3_blue', 'nearscan_B_fromscratch_blue',
    'nearscan_g2_w400_650_blue', 'nearscan_g2_w400_650_green',
    'nearscan_g2_w400_650_red',
    'nearscan_ccnn2solo_blue', 'nearscan_loopback_blue',
    'nearscan_loopbackfrz_blue', 'nearscan_ccnn2cond_blue',
} | {f'mswallscan_{a}_blue' for a in ('p16', 'p46long', 'n2long', 'n3', 'n1')}
# 干净复测臂（种子重复，从未进任何拟合）
CLEAN_SEED = {'nearscan_m3s43_green', 'nearscan_m3s43_red',
              'nearscan_m3s44_green', 'nearscan_m3s44_red'}


def first_cross(pairs, thr):
    """升 z 首越：返回 (wall_z, last_below_z, caliber)。"""
    wall = last_below = None
    for z, p in pairs:
        if p >= thr:
            wall = z
            break
        last_below = z
    if wall is None:
        return None, last_below, 'bracket'
    return wall, last_below, 'crossing'


def kappa(lam_nm, z_mm, m, pitch_mm):
    return (lam_nm * 1e-6) * z_mm / (m * pitch_mm ** 2)


def z_pred(kap, lam_nm, m, pitch_mm):
    return kap * m * pitch_mm ** 2 / (lam_nm * 1e-6)


def z_nyquist(lam_nm, n, m, pitch_mm):
    d = pitch_mm
    lam = lam_nm * 1e-6
    return (min(n, m) * d ** 2 * math.sqrt(1 - (lam / (2 * d)) ** 2)) / lam


def main():
    out = {'tag': 'qwall_loo_validation', 'prereg': 'docs/05 五十七次（卡L）',
           'calibration_anchor': 'nearscan_m3_blue (κ=1.135 fit)',
           'family_band_q_nm_mm': FAMILY_BAND_Q}

    # ---- 1. nearscan 53 臂 ----
    ns = json.load(open(os.path.join(DATA, 'nearscan_summary.json')))
    rows = []
    for key, a in ns.items():
        pairs = [(c['z'], c['psnr_mean']) for c in a['curve']]
        pairs.sort()
        wall, last_below, caliber = first_cross(pairs, a['ruler_db'])
        stored = a.get('z_wall')
        pitch = a['pitch_um'] * 1e-3
        m = M_STD
        fam = ('record_only' if key.startswith(RECORD_ONLY)
               else 'twin' if key.startswith(TWIN_PREFIXES) else 'revm3')
        zw = wall if wall is not None else stored
        r = {'arm': key, 'family': fam, 'wl_nm': a['wavelength_nm'],
             'pitch_um': a['pitch_um'], 'grid': f'{N_STD}x{M_STD}',
             'ruler_db': a['ruler_db'], 'z_wall': zw,
             'z_wall_caliber': caliber, 'stored_z_wall': stored,
             'recompute_matches_stored': (None if zw is None or stored is None
                                          else abs(zw - stored) < 1e-9),
             'grid_step_mm': 1.0}
        if zw is not None:
            r['q_wall_nm_mm'] = round(a['wavelength_nm'] * zw, 0)
            r['kappa'] = round(kappa(a['wavelength_nm'], zw, m, pitch), 4)
            if a['band_min_q']:
                r['c_window'] = round(a['wavelength_nm'] * zw / a['band_min_q'], 3)
        if key == 'nearscan_m3_blue':
            r['class'] = 'calibration'
        elif key in CLEAN_SEED:
            r['class'] = 'clean_seed_repeat'
        elif key in CONTAMINATED:
            r['class'] = 'contaminated'
        else:
            r['class'] = 'record_only' if fam == 'record_only' else 'unclassified'
        rows.append(r)

    # m3 蓝 = calibration；m3s43/s44 blue 无墙（夹逼）照记
    dev_pool = [r for r in rows if r['family'] == 'revm3' and
                r.get('kappa') is not None and r['z_wall_caliber'] == 'crossing']
    twin_pool = [r for r in rows if r['family'] == 'twin' and
                 r.get('kappa') is not None and r['z_wall_caliber'] == 'crossing']

    # ---- 2. np18 / m1920（网络墙，含 c37_validated 类）----
    for tag, verdict_key, fname, cur_key, mval, pitch_um, cls in [
            ('np18', 'c2_wall_p18', 'np18_pitch.json', 'np18_curve', 3840, 1.8,
             'c37_validated'),
            ('m1920', 'c2_wall_m1920', 'm1920_pitch.json', 'm1920_curve', 1920, 3.6,
             'c37_validated')]:
        d = json.load(open(os.path.join(DATA, fname)))
        cur = d[cur_key]
        pairs = sorted((float(z), v) for z, v in cur.items())
        thr = d.get('threshold_db', 25.0)
        wall, last_below, caliber = first_cross(pairs, thr)
        pitch = pitch_um * 1e-3
        stored = d['verdicts'][verdict_key]['z_wall_mm']
        r = {'arm': tag, 'family': 'revm3', 'class': cls, 'wl_nm': 450,
             'pitch_um': pitch_um, 'grid': f'{N_STD}x{mval}', 'ruler_db': thr,
             'z_wall': wall, 'z_wall_caliber': caliber,
             'stored_z_wall': stored,
             'recompute_matches_stored': wall == stored,
             'grid_step_mm': 1.0}
        if wall is not None:
            r['q_wall_nm_mm'] = round(450 * wall, 0)
            r['kappa'] = round(kappa(450, wall, mval, pitch), 4)
        rows.append(r)
        if wall is not None:
            dev_pool.append(r)

    # ---- 3. 算符/Nyquist 支（判据③）----
    nyq_rows = []

    def add_nyq(arm, lam, n, m, pitch_um, pairs, thr, step, note=''):
        wall, last_below, caliber = first_cross(pairs, thr)
        zq = z_nyquist(lam, n, m, pitch_um * 1e-3)
        r = {'arm': arm, 'class': 'operator', 'wl_nm': lam, 'pitch_um': pitch_um,
             'grid': f'{n}x{m}', 'ruler_db': thr, 'z_wall': wall,
             'z_wall_caliber': caliber, 'grid_step_mm': step,
             'z_nyquist_pred': round(zq, 2),
             'residual_mm': None if wall is None else round(wall - zq, 2),
             'tol_mm': step, 'note': note}
        nyq_rows.append(r)

    d = json.load(open(os.path.join(DATA, 'adam_zscan_blue.json')))
    add_nyq('adam_zscan_4k(算符闸门)', 450, 2160, 3840, 3.6,
            sorted((float(k[1:]), v['psnr_mean']) for k, v in d['results'].items()),
            30.0, 5.0, 'C30/C33')
    d = json.load(open(os.path.join(DATA, 'np18_gate_adam.json')))
    add_nyq('np18_gate(算符闸门)', 450, 2160, 3840, 1.8,
            sorted((float(k[1:]), v['psnr_mean']) for k, v in d['results'].items()),
            30.0, 2.0, 'C30')
    d = json.load(open(os.path.join(DATA, 'm1920_gate_adam.json')))
    add_nyq('m1920_gate(算符闸门)', 450, 1080, 1920, 3.6,
            sorted((float(k[1:]), v['psnr_mean']) for k, v in d['results'].items()),
            30.0, 1.0, 'C32')
    d = json.load(open(os.path.join(DATA, 'sq2160_gate_adam.json')))
    add_nyq('sq2160_gate(方形网格)', 450, 2160, 2160, 3.6,
            sorted((float(k[1:]), v['psnr_mean']) for k, v in d['results'].items()),
            30.0, 4.0, 'C33 方形 cliff')
    d = json.load(open(os.path.join(DATA, 'clam_m3.json')))
    add_nyq('clam_m3.phase(掩模触界)', 450, 2160, 3840, 3.6,
            sorted((float(k[1:]), v['psnr_mean'])
                   for k, v in d['results']['phase'].items()),
            30.0, 2.0, 'C33 三线同断')
    fv = json.load(open(os.path.join(DATA, 'fillfactor_verdict.json')))['verdicts']
    onset = fv['criterion_1_onset_shift']['1.00']['onset_z_mm']
    zq = z_nyquist(450, 2160, 3840, 3.6e-3)
    nyq_rows.append({'arm': 'fillfactor_onset(a=1.00)', 'class': 'operator',
                     'wl_nm': 450, 'pitch_um': 3.6, 'grid': '2160x3840',
                     'ruler_db': 25.0, 'z_wall': onset, 'z_wall_caliber': 'crossing',
                     'grid_step_mm': 1.0, 'z_nyquist_pred': round(zq, 2),
                     'residual_mm': round(onset - zq, 2), 'tol_mm': 1.0,
                     'note': 'C39 onset（源 verdict，1 mm 细网格）'})

    # ---- 4. 例外族（判据④，如实分档）----
    exc = [{'arm': 'SFO_orig(109M×3 单色专家)', 'family': 'exception',
            'source': 'docs/01_wall_law.md §2 补记（上游 m2_sfo dense 扫描，本树无 data JSON）',
            'walls_mm': {'blue': 85, 'green': 82, 'red': 85},
            'note': '地板抬升+振荡型失效面，三色不共线（q 38,250/42,640/54,230），'
                    '预设非本定律族（预登记判据④）'},
           {'arm': 'C24 z0=85 点专家 wrapper 口径', 'family': 'exception'}]
    for color, wl in (('green', 532), ('red', 638)):
        p = json.load(open(os.path.join(
            ROOT, 'experiments', f'nearscan_qcanon_z85_{color}', 'eval_results.json')))
        pairs = sorted((float(k[1:]), v['psnr_mean']) for k, v in p.items()
                       if isinstance(v, dict) and 'psnr_mean' in v)
        wall, lb, cal = first_cross(pairs, 25.0)
        exc[1].setdefault('walls_mm', {})[color] = wall
        exc[1].setdefault('caliber', {})[color] = cal
        exc[1].setdefault('grid_step_mm', 2.0)
    exc[1]['note'] = ('红 72 出格（C24 已记录反常）；wrapper 口径与近扫描族不同，'
                      '预设例外（预登记判据④）')

    # ---- 5. LOO 判据 ----
    def loo(pool, label):
        res = []
        ks = [r['kappa'] for r in pool]
        for i, r in enumerate(pool):
            others = [k for j, k in enumerate(ks) if j != i]
            khat = float(np.median(others))
            mval = int(r['grid'].split('x')[1])
            pred = z_pred(khat, r['wl_nm'], mval, r['pitch_um'] * 1e-3)
            resid = pred - r['z_wall']
            tol = max(r['grid_step_mm'], 0.02 * r['z_wall'])
            res.append({'arm': r['arm'], 'class': r.get('class', ''),
                        'kappa': r['kappa'], 'kappa_loo': round(khat, 4),
                        'z_pred': round(pred, 1), 'z_meas': r['z_wall'],
                        'residual_mm': round(resid, 1), 'tol_mm': round(tol, 1),
                        'pass': abs(resid) <= tol})
        return res

    dev_loo = loo(dev_pool, 'revm3')
    twin_loo = loo(twin_pool, 'twin')

    clean_rows = [r for r in dev_loo if r['class'] in ('clean_seed_repeat', 'c37_validated')]
    c1 = '成立' if all(r['pass'] for r in clean_rows) else \
         ('部分' if sum(r['pass'] for r in clean_rows) else '不成立')
    cont_rows = []
    for r in rows:
        if r.get('class') == 'contaminated' and r.get('q_wall_nm_mm'):
            q = r['q_wall_nm_mm']
            tol_q = r['wl_nm'] * r['grid_step_mm']     # ±1 网格档（该臂 λ×网格步）
            band_ok = (FAMILY_BAND_Q[0] - tol_q <= q <= FAMILY_BAND_Q[1] + tol_q)
            cont_rows.append({'arm': r['arm'], 'q_wall': q,
                              'tol_q_nm_mm': round(tol_q, 0),
                              'in_family_band': band_ok})
    c2 = '成立' if all(c['in_family_band'] for c in cont_rows) else \
         ('部分' if sum(c['in_family_band'] for c in cont_rows) else '不成立')
    c3_pass = [r for r in nyq_rows if r['residual_mm'] is not None
               and abs(r['residual_mm']) <= r['tol_mm']]
    c3 = '成立' if len(c3_pass) == len([r for r in nyq_rows if r['residual_mm'] is not None]) \
        else ('部分' if c3_pass else '不成立')

    # 窗口支（twin）c 带：预登记 c ∈ [0.82, 0.90]
    C_BAND = (0.82, 0.90)
    twin_c = [{'arm': r['arm'], 'kappa': r['kappa'], 'c_window': r.get('c_window'),
               'c_in_band': (r.get('c_window') is not None
                             and C_BAND[0] <= r['c_window'] <= C_BAND[1])}
              for r in twin_pool]
    c_pass = sum(t['c_in_band'] for t in twin_c)

    # ---- 6. 诺模图（英文标签；保守带 = 小 pitch 端 −8% 系统差，预登记读法）----
    KAP_DEV, KAP_TWIN = 1.135, 0.633
    KAP_CONS = 1.049       # np18 实测 κ（LOO 同号 −7.6% ⇒ 小 pitch 端保守下界）
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    lams = np.linspace(440, 650, 80)
    grids = [(3840, 3.6, '4K@3.6um'), (3840, 3.74, '4K@3.74um(SFO)'),
             (3840, 1.8, 'np18@1.8um'), (1920, 3.6, '1080px1920@3.6um')]
    for m, p, lab in grids:
        z = z_pred(KAP_DEV, lams, m, p * 1e-3)
        ax.plot(lams, z, '-', lw=1.6, label=f'Device leg (rev_m3, k=1.135) {lab}')
        ax.fill_between(lams, z_pred(KAP_CONS, lams, m, p * 1e-3), z,
                        color='tab:blue', alpha=0.08, lw=0)
    for m, p in [(3840, 3.6), (3840, 3.74)]:
        z = z_pred(KAP_TWIN, lams, m, p * 1e-3)
        ax.plot(lams, z, '--', lw=1.1, alpha=0.8,
                label=f'Twin family k~0.63 {"3.6" if p == 3.6 else "3.74"}um')
    zny = [z_nyquist(l, 2160, 3840, 3.6e-3) for l in lams]
    ax.plot(lams, zny, ':', lw=1.6, color='k',
            label='Nyquist leg (short dim 2160@3.6um)')
    for r in rows:
        if r.get('z_wall') is None:
            continue
        col = {'calibration': 'k', 'clean_seed_repeat': 'g', 'c37_validated': 'b',
               'contaminated': 'tab:orange', 'record_only': 'gray'}.get(r['class'], 'gray')
        mk = {'calibration': '*', 'clean_seed_repeat': '^', 'c37_validated': 's',
              'contaminated': 'o', 'record_only': 'x'}.get(r['class'], 'x')
        ax.scatter(r['wl_nm'], r['z_wall'], marker=mk, c=col,
                   s=60 if mk == '*' else 34, zorder=5,
                   edgecolors='w', linewidths=0.5)
    for r in nyq_rows:
        if r['z_wall'] is not None:
            ax.scatter(r['wl_nm'], r['z_wall'], marker='D', c='purple', s=30, zorder=5,
                       edgecolors='w', linewidths=0.5)
    ax.scatter([], [], marker='*', c='k', s=60, label='Calibration anchor (m3 blue)')
    ax.scatter([], [], marker='^', c='g', s=34, label='Clean repeats (s43/s44)')
    ax.scatter([], [], marker='s', c='b', s=34, label='C37 validated (np18/m1920)')
    ax.scatter([], [], marker='o', c='tab:orange', s=34, label='Contaminated (C4 band/P1)')
    ax.scatter([], [], marker='D', c='purple', s=30, label='Operator/Nyquist onset')
    ax.fill_between([], [], [], color='tab:blue', alpha=0.15,
                    label='Conservative band (-8% small-pitch)')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Wall position z_wall (mm)')
    ax.set_title('Wall nomogram: z_wall = k*m*pitch^2/lambda '
                 '(two families + Nyquist leg), card-L LOO blind validation')
    ax.set_ylim(0, 320)
    ax.legend(fontsize=7.5, ncol=2, loc='upper right')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    figpath = os.path.join(ROOT, 'figures', 'fig_wall_nomogram.png')
    fig.savefig(figpath, dpi=150)
    print('figure saved', figpath)

    # ---- 7. 输出 ----
    out.update({
        'device_leg_loo': dev_loo,
        'device_leg_verdict': {'criterion_1_clean': c1, 'criterion_2_contaminated': c2,
                               'clean_rows': clean_rows, 'contaminated_band': cont_rows},
        'twin_leg': {'loo': twin_loo, 'kappa_and_c': twin_c,
                     'kappa_twin_median': round(float(np.median(
                         [r['kappa'] for r in twin_pool])), 4),
                     'c_band_prereg': list(C_BAND),
                     'c_band_pass': f'{c_pass}/{len(twin_c)}'},
        'nyquist_leg': {'rows': nyq_rows, 'criterion_3': c3},
        'exceptions': exc,
        'arms_all': rows,
        'kappa_revm3_median': round(float(np.median(
            [r['kappa'] for r in dev_pool])), 4),
        'kappa_conservative_smallpitch': KAP_CONS,
        'criteria_mapping_note': (
            '① = device-leg holdouts (s43/s44, np18, m1920); operator gates and '
            'C39 onset enter under ③ (Nyquist leg) where their predictor lives '
            '(their walls are operator cliffs, not network walls).'),
    })
    outpath = os.path.join(DATA, 'qwall_loo_validation.json')
    with open(outpath, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('saved', outpath)
    print('判据① 干净臂:', c1,
          '| ② 污染臂家族带:', c2, f"({sum(c['in_family_band'] for c in cont_rows)}/{len(cont_rows)})",
          '| ③ Nyquist/算符:', c3,
          f"({len(c3_pass)}/{len([r for r in nyq_rows if r['residual_mm'] is not None])})",
          f"| 窗口支 c∈[0.82,0.90]: {c_pass}/{len(twin_c)}")
    print('κ_revm3 中位 =', out['kappa_revm3_median'],
          '| κ_twin 中位 =', out['twin_leg']['kappa_twin_median'],
          '| κ 保守(小pitch) =', KAP_CONS)
    for r in clean_rows:
        print(f"  干净臂 {r['arm']}: κ={r['kappa']} LOO预测 {r['z_pred']} vs 实测 {r['z_meas']}"
              f" (残差 {r['residual_mm']} ≤ {r['tol_mm']}) pass={r['pass']}")
    for r in nyq_rows:
        if r['residual_mm'] is not None:
            print(f"  Nyquist {r['arm']}: 实测 {r['z_wall']} vs z_nyq {r['z_nyquist_pred']}"
                  f" (残差 {r['residual_mm']} ≤ {r['tol_mm']})")
    for t in twin_c:
        if not t['c_in_band']:
            print(f"  窗口支出带 {t['arm']}: c={t['c_window']} (κ={t['kappa']})")


if __name__ == '__main__':
    main()
