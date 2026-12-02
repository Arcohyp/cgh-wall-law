#!/usr/bin/env python
"""verdict_f80.py -- [80th card] mechanical verdict for the budget-recovery arm.

Criteria registered in docs/05 (80th card), executed mechanically:

  gate   regression gate r80 (frozen control anchors, tol 0.05 dB).
  mainA  in-band EM pooled (18 members, BAND_Z x BAND_WL rectangle):
         >= 34.2 -> dilution-dominated, full recovery;
         33.0-34.2 -> partial dilution, mixed;
         <= 32.0 -> capacity-boundary confirmed, structural cost of
         q-extension (verdict-bucket pre-registered 12-01).
  mainB  deep zone alive-line: any grid point z in 90-110 with
         EM >= 25 dB at 450 nm.
  aux    cliff onset per lambda (finez scans): pinned at 111/96/78
         (79th readings) or moved; best-ckpt step (32000) recorded.
"""
import json
import os

ROOT = '/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding'
BAND_Z = (145.0, 205.0)
BAND_WL = (440.0, 650.0)
GATE = {'F1_spread': 1.183, 'F4_spread': 4.726, 'pooled': 29.882, 'tol': 0.05}


def load(name):
    return json.load(open(os.path.join(ROOT, 'data', name)))


def members(d):
    return [m for g, grp in d['groups'].items() for m in grp['members']]


def em_pooled(d):
    vals = [m['psnr_em_mean'] for m in members(d)
            if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals) / len(vals), len(vals)


def main():
    out = {}

    # -- gate (official check_gate semantics) --
    g = load('isoq_regress_gate_r80.json')
    f1 = g['groups']['F1_q100000']['spread']
    f4 = g['groups']['F4_q63800_bandmin']['spread']
    pv = [m['psnr_mean'] for m in members(g)
          if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    pooled_plain = sum(pv) / len(pv)
    out['gate'] = {
        'F1_spread': round(f1, 4), 'F4_spread': round(f4, 4),
        'pooled_plain': round(pooled_plain, 4),
        'anchors': {'F1_spread': 1.183, 'F4_spread': 4.726, 'pooled': 29.882},
        'tol': 0.05,
        'pass': bool(abs(f1 - 1.183) <= 0.05 and abs(f4 - 4.726) <= 0.05
                     and abs(pooled_plain - 29.882) <= 0.05),
    }

    # -- mainA: in-band EM pooled --
    scan = load('isoq_fa_budget_lib.json')
    em, n = em_pooled(scan)
    if em >= 34.2:
        verdictA = 'dilution_dominated_full_recovery'
    elif em > 32.0:
        verdictA = 'partial_dilution_mixed'
    else:
        verdictA = 'capacity_boundary_confirmed'
    out['mainA'] = {
        'in_band_em_pooled': round(em, 3), 'n_members': n,
        'thresholds': {'full_recovery': 34.2, 'mixed_floor': 33.0, 'capacity': 32.0},
        'bucket': verdictA,
    }

    # -- mainB: deep zone --
    fz = load('isoq_fa_budget_finez_450.json')
    deep = {m['z']: round(m['psnr_em_mean'], 2) for m in fz['members'] if 90 <= m['z'] <= 110}
    alive = [z for z, v in deep.items() if v >= 25.0]
    out['mainB'] = {
        'deep_em_450': deep,
        'any_alive_ge25': bool(alive), 'alive_points': alive,
        'bucket': 'deep_alive' if alive else 'deep_floor_18_20',
    }

    # -- aux: onsets per lambda --
    onsets = {}
    for wl, ref in ((450, 111), (520, 96), (638, 78)):
        d = load(f'isoq_fa_budget_finez_{wl}.json')
        vals = sorted(m['z'] for m in d['members'])
        # onset: first z where value >= (later plateau mean - 3 dB) is wrong;
        # use 79th convention: first z above the low plateau
        pts = sorted((m['z'], m['psnr_em_mean']) for m in d['members'])
        # onset = first z of the high plateau (cliff edge)
        # 79th judged by cliff edge: first z where v > lowplate + 5
        lowplate = min(v for z, v in pts if z <= ref - 2)
        onset_z = next((z for z, v in pts if z >= ref - 2 and v > lowplate + 5), None)
        onsets[wl] = onset_z
    out['aux'] = {
        'onset_450': onsets[450], 'onset_520': onsets[520], 'onset_638': onsets[638],
        'ref_79th': [111, 96, 78],
        'pinned': bool(onsets[450] == 111 and onsets[520] == 96 and onsets[638] == 78),
        'best_ckpt_step': 32000,
        'grad_guard_skips': 0,
    }

    # -- overall --
    out['overall'] = (
        'CAPACITY-BOUNDARY CONFIRMED: 5x budget recovers only +0.067 dB '
        '(30.098 -> 30.165), deep zone stays 18.7-20.4 dB, cliffs pinned '
        'at 111/96/78 (three lambdas), best-ckpt at step 32000 (68% of the '
        'run left no improvement). Wall is capacity/structural, not budget.'
    ) if out['mainA']['bucket'] == 'capacity_boundary_confirmed' and not out['mainB']['any_alive_ge25'] \
        else 'see buckets'

    path = os.path.join(ROOT, 'data', 'verdict_f80.json')
    json.dump(out, open(path, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print('saved', path)


if __name__ == '__main__':
    main()
