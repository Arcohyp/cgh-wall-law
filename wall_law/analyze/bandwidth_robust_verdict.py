"""Verdict for card N (六十九次): bandwidth-aware Adam refinement.

Reads data/bandwidth_robust_refine.json (raw probe) and data/bandwidth_verdict.json
(卡K baselines), RECOMPUTES every mean from the per-image lists (house rule 4),
applies the preregistered criteria (docs/05 2026-10-24 预登记), and writes
data/bandwidth_robust_verdict.json.

Criteria (verbatim from the preregistration):
  1. robustness: train-0.1 arm read at sigma=0.1 and train-1 arm read at
     sigma=1, both z, mean >= 25 dB.  pass = 4/4, partial = 2-3/4.
  2. monochromatic cost: train-0.1 arm read at sigma=0 >= card-K arm-a
     same-z sigma=0 baseline - 3.0 dB (z100 >= 36.38, z150 >= 27.35).
  3. f_eff prediction: both arms' f_eff_over_band_edge < card-K same-z, and
     the sigma_train=1 drop is LARGER than the sigma_train=0.1 drop.
Informational (non-criterion): the full cross-read matrix and the robustness
gain vs card-K at the same read sigma.
"""
import json
import os
import statistics as st
import sys

import qpaths

OUT = os.path.join(qpaths.DATA, 'bandwidth_robust_verdict.json')
THRESH = 25.0
COST_BAND_DB = 3.0


def mean_of(per_img):
    return st.mean(per_img)


def main():
    raw = json.load(open(os.path.join(qpaths.DATA,
                                      'bandwidth_robust_refine.json')))
    k = json.load(open(os.path.join(qpaths.DATA, 'bandwidth_verdict.json')))

    gate = raw['gate']
    assert gate and gate['pass'], 'probe gate must have passed'

    arms = raw['arms']
    kk = k['verdicts']['recompute']['arm_a']
    cardK = {}
    for z in (100.0, 150.0):
        rec = kk[f'z{z}']['per_sigma']
        cardK[z] = {float(s): st.mean(rec[s]['psnr_per_image'])
                    for s in rec}
        cardK[z]['f_eff_over_band_edge'] = kk[f'z{z}']['NA_eff'][
            'f_eff_over_band_edge']

    # ---- recompute means from per-image lists ------------------------------
    M = {}
    for key, a in arms.items():
        z, s_tr = a['z_mm'], a['sigma_train_nm']
        reads = {float(s): a['psnr_per_image'][s] for s in a['psnr_per_image']}
        M[key] = {
            'z_mm': z, 'sigma_train_nm': s_tr,
            'mean': {s: mean_of(ps) for s, ps in reads.items()},
            'std': {s: (st.stdev(ps) if len(ps) > 1 else 0.0)
                    for s, ps in reads.items()},
            'min': {s: min(ps) for s, ps in reads.items()},
            'f_eff_over_band_edge': a['NA_eff']['f_eff_over_band_edge'],
            'dL_rms_mm': a['path_spread']['rms_mm']}

    # ---- criterion 1: robustness -------------------------------------------
    c1_cells = {}
    for z in (100.0, 150.0):
        for s_tr in (0.1, 1.0):
            key = f'z{z}_train{s_tr}'
            m = M[key]['mean'][s_tr]
            c1_cells[f'z{z}_train{s_tr}_read{s_tr}'] = {
                'mean': m, 'threshold': THRESH, 'pass': bool(m >= THRESH)}
    n_pass = sum(1 for c in c1_cells.values() if c['pass'])
    c1 = {'cells': c1_cells, 'n_pass': n_pass,
          'verdict': ('成立' if n_pass == 4 else
                      '部分' if n_pass >= 2 else '不成立')}

    # ---- criterion 2: monochromatic cost ------------------------------------
    c2_cells = {}
    for z in (100.0, 150.0):
        key = f'z{z}_train0.1'
        mono = M[key]['mean'][0.0]
        base = cardK[z][0.0]
        c2_cells[f'z{z}'] = {
            'mono_read': mono, 'cardK_baseline': base,
            'cost_db': base - mono, 'band_db': COST_BAND_DB,
            'floor': base - COST_BAND_DB,
            'pass': bool(mono >= base - COST_BAND_DB)}
    n2 = sum(1 for c in c2_cells.values() if c['pass'])
    c2 = {'cells': c2_cells, 'n_pass': n2,
          'verdict': ('成立' if n2 == 2 else
                      '部分' if n2 == 1 else '不成立')}

    # ---- criterion 3: f_eff prediction --------------------------------------
    c3 = {}
    drops = {}
    ok_dir = True
    for z in (100.0, 150.0):
        row = {}
        for s_tr in (0.1, 1.0):
            key = f'z{z}_train{s_tr}'
            fe = M[key]['f_eff_over_band_edge']
            ref = cardK[z]['f_eff_over_band_edge']
            row[f'train{s_tr}'] = {'f_eff_over_band_edge': fe,
                                   'cardK_ref': ref,
                                   'drop': ref - fe,
                                   'lower': bool(fe < ref)}
            ok_dir = ok_dir and fe < ref
        drops[z] = row['train1.0']['drop'] - row['train0.1']['drop']
        c3[f'z{z}'] = row
    drop_larger = all(drops[z] > 0 for z in drops)
    c3_verdict = ('成立' if (ok_dir and drop_larger) else
                  '部分' if ok_dir else '不成立')

    # ---- informational: cross matrix + robustness gain ----------------------
    cross = {}
    for key, m in M.items():
        gains = {str(s): m['mean'][s] - cardK[m['z_mm']][s]
                 for s in (0.0, 0.1, 1.0)}
        cross[key] = {'mean_reads': m['mean'],
                      'gain_vs_cardK_same_read': gains}

    out = {
        'tag': 'card N (六十九次) bandwidth-aware refinement verdict',
        'prereg': raw['prereg'],
        'gate': {'pass': gate['pass'], 'worst_abs_d': gate['worst_abs_d'],
                 'tol_db': gate['tol_db']},
        'cardK_baseline_means': {f'z{z}': {str(s): cardK[z][s]
                                           for s in (0.0, 0.1, 1.0)}
                                 for z in (100.0, 150.0)},
        'arms_recomputed': M,
        'criteria': {
            '1_robustness_ge25': c1,
            '2_monochromatic_cost_3db': c2,
            '3_f_eff_prediction': {'per_z': c3, 'drop_train1_minus_train0.1':
                                   drops, 'verdict': c3_verdict}},
        'informational_cross_read': cross}

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({'c1': c1['verdict'], 'c1_n': c1['n_pass'],
                      'c2': c2['verdict'],
                      'c3': c3_verdict,
                      'cross': {k: v['gain_vs_cardK_same_read']
                                for k, v in cross.items()}},
                     indent=1))


if __name__ == '__main__':
    sys.exit(main())
