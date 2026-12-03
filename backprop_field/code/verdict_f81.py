# -*- coding: utf-8 -*-
"""verdict_f81.py -- [81st card] mechanical verdict: deep-zone hybrid delivery.

Criteria registered in docs/05 (81st card, pre-registered 2026-12-02,
criteria locked BEFORE numbers; dz grid infrastructure note disclosed
in-log before arm B data existed):

  gate   regression gate r81 (frozen control anchors, tol 0.1%).
  mainA  deep-zone live line (arm A narrow-band generalist):
         z = 90 / 100 / 110 at 450 nm, EM-PSNR >= 25.0 on ALL three
         -> deep zone bought by a narrow-band generalist;
         any point < 25 -> narrow band not enough, specialists
         must be per-point.
  mainB  specialist-library junction (arm B coverage radius):
         z=95 specialist vs z in [90, 100] (+-5 mm) EM >= 25.0
         -> single specialist covers +-5 mm;
         only z=95 itself >= 25 (collapse within +-1 grid step)
         -> coverage radius < grid step, library-cost explosion.
  mainC  deep-zone upper-bound anchor (Adam K=200, per-image):
         expected 28+ (P0h operator-health re-check at q >= 36k);
         any point < 25 -> operator pathological there, delivery
         needs a different operator caliber.
  aux    arm A onset per lambda (finez scans; ref 79th/80th 111/96/78),
         arm B train-probe overfit sentinel (record, not judge).
"""
import json
import os

ROOT = '/mnt/sda/chengxirun/hologram_task/expanded_work/backprop_field_encoding'
BAND_Z = (145.0, 205.0)
BAND_WL = (440.0, 650.0)
GATE = {'F1_spread': 1.1825, 'F4_spread': 4.7260, 'pooled_plain': 29.8819,
        'tol_pct': 0.001}
Z95_RADIUS = (-5.0, 5.0)
ADAM_FLOOR = 25.0
DEEP_LINE = [90.0, 100.0, 110.0]


def load(name):
    return json.load(open(os.path.join(ROOT, 'data', name)))


def members(d):
    return [m for g, grp in d['groups'].items() for m in grp['members']]


def gate_pass(g):
    f1 = g['groups']['F1_q100000']['spread']
    f4 = g['groups']['F4_q63800_bandmin']['spread']
    pv = [m['psnr_mean'] for m in members(g)
          if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    pooled = sum(pv) / len(pv)
    ok = all(abs(a - b) / b <= GATE['tol_pct'] for a, b in
             ((f1, GATE['F1_spread']), (f4, GATE['F4_spread']),
              (pooled, GATE['pooled_plain'])))
    return {'F1_spread': round(f1, 4), 'F4_spread': round(f4, 4),
            'pooled_plain': round(pooled, 4), 'tol_pct': GATE['tol_pct'],
            'pass': bool(ok)}, ok


def main():
    out = {'card': 'f81', 'title': 'deep-zone hybrid delivery'}

    # ---- gate (r81, frozen control) ----
    g = load('isoq_regress_gate_r81.json')
    out['gate'], ok_gate = gate_pass(g)

    # ---- mainA: arm A deep live-line (z=90/100/110 @450) ----
    fz = load('isoq_f81deepband_finez_450.json')
    deep = {int(m['z']): round(m['psnr_em_mean'], 2) for m in fz['members']
            if 90 <= m['z'] <= 110}
    alive = [z for z in DEEP_LINE if deep.get(z, -1) >= 25.0]
    if len(alive) == 3:
        verdictA = 'deep_zone_bought_by_narrow_band_generalist'
    elif not alive:
        verdictA = 'narrow_band_insufficient_per_point_specialists'
    else:
        verdictA = 'mixed_partial_deep_coverage'
    out['mainA'] = {
        'deep_em_450': deep,
        'alive_points': alive,
        'threshold': 25.0,
        'bucket': verdictA,
    }

    # ---- mainB: z=95 specialist coverage radius ----
    cv = load('f81_pt95_crossval.json')
    rows = {round(r['z'], 2): r for r in cv['rows'] if r['wl_nm'] == 450.0}
    radius = {}
    for dz in (-5.0, -4.0, 0.0, 4.0, 5.0):
        z = 95.0 + dz
        r = rows.get(round(z, 2))
        radius[f'dz{dz:+.0f}'] = round(r['em_psnr_60img'], 2) if r else None
    in_radius = [v for v in radius.values() if v is not None]
    only_center = (radius.get('dz+0') is not None
                   and radius.get('dz+0') >= 25.0
                   and all(v is None or v < 25.0
                           for k, v in radius.items() if k != 'dz+0'))
    if in_radius and min(in_radius) >= 25.0:
        verdictB = 'single_specialist_covers_5mm'
    elif only_center:
        verdictB = 'coverage_radius_below_grid_step_library_cost_explosion'
    else:
        verdictB = 'partial_radius'
    out['mainB'] = {
        'z95_specialist_rows': radius,
        'registered_band': '[90,100] (+-5mm)',
        'threshold': 25.0,
        'bucket': verdictB,
    }

    # ---- mainC: Adam K=200 anchors ----
    ad = load('f81_adam_anchor.json')
    anchors = {int(r['z']): round(r['mean_em_psnr'], 2) for r in ad['results']}
    pathological = [z for z, v in anchors.items() if v < ADAM_FLOOR]
    out['mainC'] = {
        'adam_k200_6img': anchors,
        'floor': ADAM_FLOOR,
        'any_pathological_below_25': bool(pathological),
        'pathological_points': pathological,
        'bucket': ('operator_healthy_all_ge25'
                   if not pathological else 'operator_pathological'),
    }

    # ---- aux: arm A onsets + arm B train-probe sentinel ----
    onsets = {}
    for wl, ref in ((450, 111), (520, 96), (638, 78)):
        d = load(f'isoq_f81deepband_finez_{wl}.json')
        pts = sorted((m['z'], m['psnr_em_mean']) for m in d['members'])
        lowplate = min(v for z, v in pts if z <= ref - 2)
        onset_z = next((z for z, v in pts if z >= ref - 2 and v > lowplate + 5),
                       None)
        onsets[wl] = onset_z
    out['aux'] = {
        'onset_450': onsets[450], 'onset_520': onsets[520],
        'onset_638': onsets[638], 'ref_79th_80th': [111, 96, 78],
        'onset_pinned': bool(onsets[450] == 111 and onsets[520] == 96
                             and onsets[638] == 78),
        'armB_trainprobe_sentinel': 'per-specialist train.json, recorded not judged',
    }

    # ---- overall (buckets; prose finalized after data) ----
    out['overall'] = {
        'gate': 'PASS' if ok_gate else 'FAIL->VOID',
        'mainA': verdictA, 'mainB': verdictB, 'mainC': out['mainC']['bucket'],
    }

    path = os.path.join(ROOT, 'data', 'verdict_f81.json')
    json.dump(out, open(path, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print('saved', path)


if __name__ == '__main__':
    main()
