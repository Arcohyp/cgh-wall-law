"""verdict_f84.py -- [84th card, D step] mechanical verdict for the
cross-framework wall retest (prescription for SGWN's net).

Pre-registered criteria (docs/05 84th), executed mechanically:

  mainA  em-onset (first z with em >= 25 in the fine grid) moves from
         baseline 111 to <= 110  -> 'prescription_works'
         stays >= 111 AND deep (z<=110) em mean < 15  -> 'no_cure_in_framework'
         otherwise  -> 'mixed'
  mainB  native int readings at z <= 110 reaching >= 20 dB  -> revived
         under their caliber too (aux, not the primary gate)
  mainC  in-band em mean drop vs baseline anchors (isoq_sgwn_h2h_lib.json
         BAND_Z 145-205 member-mean) < 3 dB -> 'no_forgetting'
         >= 5 dB -> 'catastrophic_forgetting', prescription VOID
  VOID   deep-window em mean < 20 dB -> training did not converge

Baseline (zero-cost control, G4/83rd data):
  isoq_sgwn_finez_450.json   em onset z=111, deep readings 26.4+ ABOVE 111
                              only; plain readings ~13.9, em 26-35 for
                              z>=111 -- deep (z<=110) em ~11-13 from G4.
  sgwn_em_finez_450.json     native caliber: smooth 39.8 -> 38.4.
"""
import argparse
import json
import os

import qpaths  # noqa: F401

BASELINE_EM = 'isoq_sgwn_finez_450.json'
BASELINE_H2H = 'isoq_sgwn_h2h_lib.json'
ONSET_THRESHOLD = 25.0
DEEP_Z_MAX = 110.0
DEEP_EM_CURE = 15.0
DEEP_EM_VOID = 20.0
NATIVE_REVIVE = 20.0
FORGET_DROP = 3.0
FORGET_VOID = 5.0


def load(name):
    with open(os.path.join(qpaths.DATA, name)) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-json', required=True,
                    help='sgwn_finetuned_eval_ft_epochN.json')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ev = load(args.eval_json)

    d = {'card': '84th', 'eval_json': args.eval_json,
         'criteria': {
             'onset_threshold': ONSET_THRESHOLD,
             'deep_z_max': DEEP_Z_MAX,
             'deep_em_cure': DEEP_EM_CURE,
             'deep_em_void': DEEP_EM_VOID,
             'native_revive': NATIVE_REVIVE,
             'forget_drop_db': FORGET_DROP,
             'forget_void_db': FORGET_VOID}}

    # ---- VOID guard first ----
    deep_em = ev.get('em_deep_mean')
    void = deep_em is not None and deep_em < DEEP_EM_VOID
    d['A_deep_em_mean'] = deep_em
    d['VOID'] = bool(void)

    # ---- mainA ----
    onset = ev.get('em_onset_z')
    d['A_em_onset_z'] = onset
    if void:
        d['A_verdict'] = 'VOID_training_not_converged'
    elif onset is not None and onset <= 110.0:
        d['A_verdict'] = 'prescription_works_cross_framework'
    elif onset is not None and onset >= 111.0 and (deep_em is None or deep_em < DEEP_EM_CURE):
        d['A_verdict'] = 'no_cure_within_their_framework'
    else:
        d['A_verdict'] = 'mixed'

    # ---- mainB ----
    nd = ev.get('native_deep_max')
    d['B_native_deep_max_int'] = nd
    if nd is not None:
        d['B_verdict'] = ('revived_under_native_too' if nd >= NATIVE_REVIVE
                          else 'not_revived_under_native')
    else:
        d['B_verdict'] = 'not_measured'

    # ---- mainC (in-band forgetting) ----
    try:
        h2h = load(BASELINE_H2H)
        vals = []
        for g in h2h['groups'].values():
            for m in g['members']:
                if 145.0 <= m['z'] <= 205.0 and 440.0 <= m['wl_nm'] <= 650.0:
                    vals.append(m['psnr_em_mean'])
        base_inband = sum(vals) / len(vals) if vals else None
    except Exception as e:
        base_inband = None
        d['C_baseline_error'] = str(e)
    ft_inband = ev.get('inband_em_mean')
    d['C_baseline_inband_em'] = round(base_inband, 3) if base_inband else None
    d['C_finetuned_inband_em'] = ft_inband
    if base_inband and ft_inband:
        drop = base_inband - ft_inband
        d['C_drop_db'] = round(drop, 3)
        if void:
            d['C_verdict'] = 'VOID'
        elif drop >= FORGET_VOID:
            d['C_verdict'] = 'catastrophic_forgetting_prescription_VOID'
        elif drop >= FORGET_DROP:
            d['C_verdict'] = 'inband_degradation'
        else:
            d['C_verdict'] = 'no_forgetting'
    else:
        d['C_verdict'] = 'not_measured'

    # ---- overall ----
    if void:
        d['overall'] = 'VOID'
    else:
        a = d['A_verdict']
        c = d['C_verdict']
        if a == 'prescription_works_cross_framework' and c in (
                'no_forgetting', 'inband_degradation'):
            d['overall'] = 'WALL_CROSSFRAME_CURED'   # solution is paradigm-agnostic
        elif a == 'no_cure_within_their_framework':
            d['overall'] = 'WALL_NEEDS_HONEST_OPTICS_TRAINING'  # 4th direction does not cross
        else:
            d['overall'] = 'MIXED'

    out = args.out or os.path.join(qpaths.DATA, 'verdict_f84.json')
    with open(out, 'w') as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print(json.dumps(d, ensure_ascii=False, indent=1))
    print(f'written {out}')


if __name__ == '__main__':
    main()
