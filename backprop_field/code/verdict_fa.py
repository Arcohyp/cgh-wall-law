"""verdict_fa.py -- [75th card] mechanical verdict for the F-a fusion arm.

Criteria registered in docs/05 (75th card), executed mechanically:

  gate   regression gate (plain anchors 1.183/4.726/29.882, tol 0.05).
  main1  in-band pooled PLAIN (18 members) >= 29.882 + 0.3 = 30.182.
  main2  edge-band recovery: z=120@450 (C1 member) EM > 25 SUCCESS /
         18-25 PARTIAL / < 18 FAIL.
  main3  no new cliff: C1 onset (em means, this-arm in-band - 3 dB,
         q <= 63,800) must be < 52,250 (training-domain lower bound) or
         none-in-scan; onset inside the trained domain -> FAIL.
         Conjunction guard (R3 clause): flat-low-score is not "no cliff"
         -- if main2 FAIL, main3 SUCCESS is downgraded.
  aux    F4 spread, C2 sweep, z=150 vs expert 33.5, in-band em pooled vs
         SGWN 34.745 -- recorded, not judged.
"""
import argparse
import json
import os

import qpaths  # noqa: F401
from verdict_r3 import check_gate

BAND_Z = (145.0, 205.0)
BAND_WL = (440.0, 650.0)
BAND_MIN_Q = 63800.0
DROP_DB = 3.0
CTRL_POOLED = 29.882
MAIN1_LINE = CTRL_POOLED + 0.3
Q_TRAIN_MIN = 52250.0
SGWN_EM = 34.745


def members(d):
    return [(g, m) for g, grp in d['groups'].items() for m in grp['members']]


def pooled(d, key):
    vals = [m[key] for _, m in members(d)
            if BAND_Z[0] <= m['z'] <= BAND_Z[1]
            and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals) / len(vals), len(vals)


def onset(d, key, in_band_mean):
    c1 = d['groups']['C1_z_at_450nm']['members']
    pts = [m for m in c1 if m['q'] <= BAND_MIN_Q]
    bad = [m for m in pts if in_band_mean - m[key] > DROP_DB]
    if not bad:
        return {'q': None, 'none_in_scan': True, 'n_scanned': len(pts)}
    w = max(bad, key=lambda m: m['q'])
    return {'q': w['q'], 'none_in_scan': False, 'z': w['z'],
            'psnr': w[key], 'n_bad': len(bad)}


def at_z(d, z0, key):
    return next((m[key] for m in d['groups']['C1_z_at_450nm']['members']
                 if abs(m['z'] - z0) < 1e-6), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan', default=os.path.join(qpaths.DATA, 'isoq_fa_fusion_lib.json'))
    ap.add_argument('--gate', default=os.path.join(qpaths.DATA, 'isoq_regress_gate_r75.json'))
    ap.add_argument('--out', default=os.path.join(qpaths.DATA, 'verdict_fa.json'))
    args = ap.parse_args()

    gate = check_gate(args.gate)
    if not gate['pass']:
        out = {'arm': 'F-a_fusion', 'regression_gate': gate,
               'verdict': 'VOID (regression gate failed)'}
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return

    d = json.load(open(args.scan))
    pooled_plain, n = pooled(d, 'psnr_mean')
    pooled_em, _ = pooled(d, 'psnr_em_mean')
    z120_em = at_z(d, 120.0, 'psnr_em_mean')
    z150_plain = at_z(d, 150.0, 'psnr_mean')
    on_em = onset(d, 'psnr_em_mean', pooled_em)
    on_plain = onset(d, 'psnr_mean', pooled_plain)

    main1 = 'PASS' if pooled_plain >= MAIN1_LINE else 'FAIL'
    if z120_em is None:
        main2 = 'n/a'
    elif z120_em > 25.0:
        main2 = 'SUCCESS'
    elif z120_em >= 18.0:
        main2 = 'PARTIAL'
    else:
        main2 = 'FAIL'

    if on_em['none_in_scan'] or (on_em['q'] is not None and on_em['q'] < Q_TRAIN_MIN):
        main3 = 'SUCCESS'
    else:
        main3 = f'FAIL (onset q={on_em["q"]} inside trained domain >= {Q_TRAIN_MIN:.0f})'
    # registered conjunction: flat-low-score is not "no cliff"
    if main3 == 'SUCCESS' and main2 == 'FAIL':
        main3 = 'FAIL(conjunction: flat-low-score)'

    f4 = d['groups']['F4_q63800_bandmin']['members']
    f4_spread_em = max(m['psnr_em_mean'] for m in f4) - min(m['psnr_em_mean'] for m in f4)
    c2 = [(m['wl_nm'], round(m['psnr_mean'], 3), round(m['psnr_em_mean'], 3))
          for m in d['groups']['C2_wl_at_150mm']['members']]
    c1 = [(m['z'], m['q'], round(m['psnr_mean'], 3), round(m['psnr_em_mean'], 3))
          for m in d['groups']['C1_z_at_450nm']['members']]

    verdict = {
        'arm': 'F-a_fusion_rfield_cond_qstrat_emloss_20k',
        'params': d['params'],
        'scan_json': os.path.basename(args.scan),
        'regression_gate': gate,
        'in_band_pooled_plain': round(pooled_plain, 3),
        'in_band_pooled_em': round(pooled_em, 3),
        'in_band_n': n,
        'criterion_main1_band': f'{main1} (plain {pooled_plain:.3f} vs line {MAIN1_LINE:.3f})',
        'criterion_main2_edge': f'{main2} (z=120 em = '
                                f'{None if z120_em is None else round(z120_em, 3)})',
        'criterion_main3_no_new_cliff': main3,
        'onset_em': on_em,
        'onset_plain_record': on_plain,
        'z120_em': None if z120_em is None else round(z120_em, 3),
        'z150_plain': None if z150_plain is None else round(z150_plain, 3),
        'z150_expert_ref': 33.5,
        'f4_spread_em': round(f4_spread_em, 3),
        'sgwn_em_ref': SGWN_EM,
        'delta_em_vs_sgwn': round(pooled_em - SGWN_EM, 3),
        'c1_zsweep': c1,
        'c2_wlsweep': c2,
    }
    with open(args.out, 'w') as f:
        json.dump(verdict, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: verdict[k] for k in
                      ('in_band_pooled_plain', 'in_band_pooled_em',
                       'criterion_main1_band', 'criterion_main2_edge',
                       'criterion_main3_no_new_cliff', 'z120_em',
                       'delta_em_vs_sgwn')},
                     indent=1, ensure_ascii=False))
    print('saved', args.out)


if __name__ == '__main__':
    main()
