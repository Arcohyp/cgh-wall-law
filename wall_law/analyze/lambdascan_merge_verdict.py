"""档 2 合并与判决：11 λ 实测面（零新算力；docs/05 五十九次预登记判据①–⑤）。

读 8 新档 data/lambdascan_fine_<λ>.json + 3 锚 data/delivery_cert_fine_
{blue,green,red}.json（同管线同图集，合法合并，判据③的闸门），做：
1. 结构合并闸门：z 列 / pipeline / num_samples / image_ids 逐位一致；
2. 并 11 λ 带：每带两口径——env3（逐 z 三成员最优，交付覆盖证书口径，
   与各 JSON 自带 envelope_mean 逐位对账）与 two_w（f2_freqenc/bank_exp90
   两 λ-条件化成员最优，档 1 图 two_w_mean 同口径）；
3. 按冻结判据判读：① 相邻 λ 带逐 z 差中位；② 池化 (q=λz, Q) 对滑动中值
   f 残差 std；③ 各带折点 q（台地跌 0.5 dB）落 net-only 墙带
   56,250–57,420 ±3%；④ z85 近墙地板随 λ 曲线在 585–638 段形态；⑤ 去趋势
   梳周期跨 λ 连续性。
产物：data/lambdascan_merged_11lam.json（全部数字可重算，家规 4）。

用法：/home/<USER>/.conda/envs/env/bin/python analyze/lambdascan_merge_verdict.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_q_surface_tier1 as t1  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
NEW_LAMS = [469, 488, 507, 526, 549, 566, 585, 608]
ANCHOR_FILES = {450: 'delivery_cert_fine_blue.json',
                532: 'delivery_cert_fine_green.json',
                638: 'delivery_cert_fine_red.json'}
MEMBERS = ['bank_m3', 'f2_freqenc', 'bank_exp90']
TWO_W = ['f2_freqenc', 'bank_exp90']
NET_WALL = (56250.0, 57420.0)   # net-only 墙带（判据③目标，nm·mm）
NET_WALL_TOL = 0.03


def load_member_val(d, z, m):
    v = d['per_z'][f'z{z:.0f}'][m]
    return float(v['psnr_mean']) if isinstance(v, dict) else float(v)


def load_all():
    """→ {wl: {'z': z_arr, 'members': {m: arr}, 'env3': arr, 'two_w': arr}}"""
    out = {}
    for wl, fn in list(ANCHOR_FILES.items()):
        d = json.load(open(os.path.join(ROOT, 'data', fn)))
        out[wl] = build_band(wl, d)
    for wl in NEW_LAMS:
        d = json.load(open(os.path.join(ROOT, 'data',
                                         f'lambdascan_fine_{wl}.json')))
        out[wl] = build_band(wl, d)
    return out


def build_band(wl, d):
    zs = np.array(d['z_list'], dtype=float)
    mem = {m: np.array([load_member_val(d, z, m) for z in zs])
           for m in MEMBERS}
    env3 = np.array([max(mem[m][i] for m in MEMBERS) for i in range(len(zs))])
    tw = np.array([max(mem[m][i] for m in TWO_W) for i in range(len(zs))])
    # 对账：env3 必须与 JSON 自带 envelope_mean 逐位一致（家规 4）
    for i, z in enumerate(zs):
        assert abs(env3[i] - float(d['per_z'][f'z{z:.0f}']['envelope_mean'])) \
            < 1e-9, f'envelope mismatch wl{wl} z{z}'
    return {'z': zs, 'members': mem, 'env3': env3, 'two_w': tw}


def structure_gate(bands):
    """闸门：z 列与协议字段逐位一致（11 JSON）。"""
    ref = None
    report = {}
    for wl in sorted(bands):
        fn = ANCHOR_FILES.get(wl, f'lambdascan_fine_{wl}.json')
        d = json.load(open(os.path.join(ROOT, 'data', fn)))
        key = (tuple(d['z_list']), d['protocol']['pipeline'],
               d['protocol']['num_samples'], d['protocol']['image_ids'])
        report[wl] = {'file': fn, 'z_n': len(d['z_list']),
                      'protocol': d['protocol']['pipeline']}
        if ref is None:
            ref = key
        else:
            assert key == ref, f'structure mismatch at wl={wl}'
    return {'pass': True, 'z_n': len(ref[0]), 'pipeline': ref[1],
            'num_samples': ref[2], 'image_ids': ref[3], 'files': report}


def pool(bands, qty, lams=None):
    pts = []
    for wl in sorted(lams or bands):
        for z, q in zip(bands[wl]['z'], bands[wl][qty]):
            pts.append((wl * z, q))
    pts.sort()
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))


def crit1_adjacency(bands, qty):
    """① 相邻 λ 带（11 λ 排序后 10 对）逐 z 差的中位绝对值。"""
    lams = sorted(bands)
    rows = []
    for a, b in zip(lams[:-1], lams[1:]):
        dlam = b - a
        diff = np.abs(bands[a][qty] - bands[b][qty])
        rows.append({'pair': f'{a}-{b}', 'dlam': dlam,
                     'median_abs_diff': round(float(np.median(diff)), 3),
                     'max_abs_diff': round(float(np.max(diff)), 3)})
    meds = [r['median_abs_diff'] for r in rows]
    return {'quantity': qty, 'pairs': rows,
            'worst_median': round(max(meds), 3),
            'worst_pair': rows[int(np.argmax(meds))]['pair']}


def crit2_collapse(bands, qty):
    """② 池化 (q,Q) 对滑动中值 f 的残差 std。"""
    q_all, p_all = pool(bands, qty)
    f_s = t1.smooth_f(q_all, p_all, q_all)
    resid = p_all - f_s
    return {'quantity': qty, 'n_points': int(len(q_all)),
            'resid_std': round(float(np.std(resid)), 3),
            'resid_p95': round(float(np.percentile(np.abs(resid), 95)), 3)}


def band_knee(wl, zs, ps):
    """单带折点：台地（头 10% 中位）跌 0.5 dB 的首个 q（q=λz 升序）。
    返回 (plateau, knee_q)；带内全程未跌 0.5 dB 返回 None。"""
    q = wl * zs
    order = np.argsort(q)
    q_s, p_s = q[order], ps[order]
    plateau = float(np.median(p_s[:max(2, len(p_s) // 10)]))
    f_s = t1.smooth_f(q_s, p_s, q_s)
    below = np.where(f_s < plateau - 0.5)[0]
    knee = float(q_s[below[0]]) if len(below) else None
    return plateau, knee


def crit3_knees(bands, qty):
    lo, hi = NET_WALL
    rows = []
    for wl in sorted(bands):
        plateau, knee = band_knee(wl, bands[wl]['z'], bands[wl][qty])
        rows.append({'wl': wl, 'plateau': round(plateau, 2),
                     'knee_q': None if knee is None else round(knee),
                     'in_band': None if knee is None else bool(
                         lo * (1 - NET_WALL_TOL) <= knee
                         <= hi * (1 + NET_WALL_TOL))})
    n_in = sum(1 for r in rows if r['in_band'])
    n_knee = sum(1 for r in rows if r['knee_q'] is not None)
    return {'quantity': qty, 'target_band': list(NET_WALL),
            'tolerance': NET_WALL_TOL, 'rows': rows,
            'n_knee_found': n_knee, 'n_in_band': n_in}


def crit4_floor(bands, qty):
    """④ 近墙地板 Q(λ, z85) 随 λ 曲线（585–638 段形态目检 + 数值）。"""
    lams = sorted(bands)
    floor = [round(float(bands[wl][qty][0]), 2) for wl in lams]
    return {'quantity': qty, 'lams': lams, 'Q_at_z85': floor,
            'drop_566_to_638': round(float(bands[638][qty][0]
                                           - bands[566][qty][0]), 2)}


def crit5_comb(bands, qty):
    """⑤ 去趋势梳周期：宽带滑动中值去趋势后逐峰间距中位（z, mm）。"""
    rows = []
    for wl in sorted(bands):
        zs, ps = bands[wl]['z'], bands[wl][qty]
        trend = t1.smooth_f(wl * zs, ps, wl * zs)
        det = ps - trend
        # 局部极大（严格大于两邻；1 mm 网格 ⇒ 周期 ≥2 mm 可辨）
        peaks = [i for i in range(1, len(det) - 1)
                 if det[i] > det[i - 1] and det[i] >= det[i + 1]]
        gaps = [zs[peaks[k + 1]] - zs[peaks[k]] for k in range(len(peaks) - 1)]
        med = float(np.median(gaps)) if gaps else None
        rows.append({'wl': wl, 'n_peaks': len(peaks),
                     'median_period_mm': None if med is None else round(med, 1),
                     'periods': [round(g, 1) for g in gaps]})
    return {'quantity': qty, 'rows': rows}


def band_knee_trend(wl, zs, ps):
    """事后梳稳健折点（非冻结判据）：先去梳（趋势 = 池化口径滑动中值）再
    取台地跌 0.5 dB 的首个 q。549 带 z85 梳峰（43.28）曾把冻结口径的
    plateau 顶高 1.5 dB 制造假折点，此口径专治该类边缘梳伪影。"""
    q = wl * zs
    order = np.argsort(q)
    q_s, p_s = q[order], ps[order]
    trend = t1.smooth_f(q_s, p_s, q_s)
    plateau = float(np.median(trend[:max(2, len(trend) // 10)]))
    below = np.where(trend < plateau - 0.5)[0]
    knee = float(q_s[below[0]]) if len(below) else None
    return plateau, knee


def crit3_posthoc(bands, qty):
    lo, hi = NET_WALL
    rows = []
    for wl in sorted(bands):
        plateau, knee = band_knee_trend(wl, bands[wl]['z'], bands[wl][qty])
        rows.append({'wl': wl, 'plateau': round(plateau, 2),
                     'knee_q': None if knee is None else round(knee),
                     'in_band': None if knee is None else bool(
                         lo * (1 - NET_WALL_TOL) <= knee
                         <= hi * (1 + NET_WALL_TOL))})
    n_in = sum(1 for r in rows if r['in_band'])
    return {'quantity': qty, 'note': 'post-hoc comb-robust knee, NOT frozen',
            'rows': rows, 'n_in_band': n_in}


def verdict(c1, c2, c3):
    v = {}
    w = c1['worst_median']
    v['c1'] = ('成立' if w <= 1.5 else '部分' if w <= 3.0 else '不成立')
    s = c2['resid_std']
    v['c2'] = ('成立' if s <= 1.5 else '部分' if s <= 2.5 else '不成立')
    # ③：判据原文 = 8/8 新 λ 全落 / 6–7 / <6（含 3 锚 11 带全报，判定按 11 带
    # 报两个口径：新 8 带计数为主）
    n_in_new = sum(1 for r in c3['rows'] if r['wl'] in NEW_LAMS and r['in_band'])
    v['c3'] = ('成立' if n_in_new == 8 else '部分' if n_in_new >= 6
               else '不成立')
    v['c3_n_in_new'] = n_in_new
    return v


def main():
    bands = load_all()
    gate = structure_gate(bands)
    print('gate PASS: z_n', gate['z_n'], '| pipeline:', gate['pipeline'][:60],
          '| n_samples', gate['num_samples'])

    out = {'tag': 'lambdascan_merged_11lam',
           'lambdas_nm': sorted(bands),
           'z_list': list(bands[450]['z']),
           'quantities': {
               'env3': 'per-z best over 3 members (delivery cert envelope)',
               'two_w': 'per-z best over f2_freqenc/bank_exp90 '
                        '(tier-1 two_w_mean convention)'},
           'gate': gate, 'criteria': {}}

    c = out['criteria']
    c['c1_adjacency_env3'] = crit1_adjacency(bands, 'env3')
    c['c1_adjacency_two_w'] = crit1_adjacency(bands, 'two_w')
    c['c2_collapse_env3'] = crit2_collapse(bands, 'env3')
    c['c2_collapse_two_w'] = crit2_collapse(bands, 'two_w')
    c['c3_knees_env3'] = crit3_knees(bands, 'env3')
    c['c3_knees_two_w'] = crit3_knees(bands, 'two_w')
    c['c3_posthoc_env3'] = crit3_posthoc(bands, 'env3')
    c['c3_posthoc_two_w'] = crit3_posthoc(bands, 'two_w')
    c['c4_floor_env3'] = crit4_floor(bands, 'env3')
    c['c4_floor_two_w'] = crit4_floor(bands, 'two_w')
    c['c5_comb_env3'] = crit5_comb(bands, 'env3')
    c['c5_comb_two_w'] = crit5_comb(bands, 'two_w')

    c['verdict_env3'] = verdict(c['c1_adjacency_env3'], c['c2_collapse_env3'],
                                c['c3_knees_env3'])
    c['verdict_two_w'] = verdict(c['c1_adjacency_two_w'],
                                 c['c2_collapse_two_w'],
                                 c['c3_knees_two_w'])

    # 全带数字落盘（家规 4：每个 docs 数字可由此重算）
    out['bands'] = {}
    for wl in sorted(bands):
        b = bands[wl]
        out['bands'][str(wl)] = {
            'env3': [round(float(v), 4) for v in b['env3']],
            'two_w': [round(float(v), 4) for v in b['two_w']],
            **{m: [round(float(v), 4) for v in b['members'][m]]
               for m in MEMBERS}}

    path = os.path.join(ROOT, 'data', 'lambdascan_merged_11lam.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('saved', path)

    # 程序化体检：env3 必须等于各源 JSON 的 envelope_mean（结构闸门内已断言，
    # 此处再对合并文件回算一遍）；knee 数与带数对账
    chk = json.load(open(path))
    for wl, fn in ANCHOR_FILES.items():
        d = json.load(open(os.path.join(ROOT, 'data', fn)))
        for i, z in enumerate(d['z_list']):
            assert abs(chk['bands'][str(wl)]['env3'][i]
                       - float(d['per_z'][f'z{z:.0f}']['envelope_mean'])) < 1e-9
    for r in c['c3_knees_env3']['rows']:
        assert r['knee_q'] is not None, f'no knee wl{r["wl"]}'
    print('QA: env3 == source envelope_mean (3 anchors, 50 z each); '
          'all 11 knees found')
    print('verdict(env3):', c['verdict_env3'])
    print('verdict(two_w):', c['verdict_two_w'])
    print('c1 worst median |ΔQ| env3 =', c['c1_adjacency_env3']['worst_median'],
          'dB @', c['c1_adjacency_env3']['worst_pair'])
    print('c2 resid std env3 =', c['c2_collapse_env3']['resid_std'],
          'two_w =', c['c2_collapse_two_w']['resid_std'])
    for r in c['c3_knees_env3']['rows']:
        print(f"  knee wl={r['wl']}: plateau={r['plateau']} "
              f"q={r['knee_q']} in_band={r['in_band']}")
    print('c4 Q(z85) env3:', c['c4_floor_env3']['Q_at_z85'])
    print('c5 periods env3:',
          [(r['wl'], r['median_period_mm']) for r in c['c5_comb_env3']['rows']])


if __name__ == '__main__':
    main()
