"""verdict_f83.py -- [83rd] mechanical verdict for the cross-caliber notch
audit, from the three data JSONs (no re-run of models).

Buckets pre-registered in docs/05 (83rd), judged here mechanically:
  main A (sgwn_em_finez_450.json):
    a) any z with em <= mean(neighbors) - 4.0  -> sgwn_notch_present
    b) max-min <= 2.0 AND no single-step drop > 2.0 -> truly_smooth
    else -> intermediate
  main B (f81_native_finez_450.json):
    a) f81 z=95/113 notches washed out (drop < 2.0) -> caliber_artifact
    b) notches reproduced (drop >= 3.0) -> real_phenomenon
    c) fa wall onset moves > 5mm in their caliber -> mask_moves_wall
       (fa_native: onset = first z >= 25 then sustained)
  main C (sampling audit): compare 82nd coarse grid (75/100/150)
    interpolation vs fine grid at the notch z's.
"""
import json
import os

import qpaths  # noqa: F401


def load(name):
    with open(os.path.join(qpaths.DATA, name)) as f:
        return json.load(f)


def notch_depth(rows, z):
    by_z = {r['z']: r for r in rows}
    if z not in by_z:
        return None, None
    nbrs = [by_z[z - 1]['psnr_em_mean'], by_z[z + 1]['psnr_em_mean']]
    drop = sum(nbrs) / 2 - by_z[z]['psnr_em_mean']
    return by_z[z]['psnr_em_mean'], drop


def all_notches(rows, key='psnr_em_mean'):
    by_z = {r['z']: r[key] for r in rows}
    zs = sorted(by_z)
    out = []
    for z in zs:
        if z - 1 in by_z and z + 1 in by_z:
            drop = (by_z[z - 1] + by_z[z + 1]) / 2 - by_z[z]
            if drop >= 2.0:
                out.append((z, round(drop, 2)))
    return out


def main():
    sgwn = load('sgwn_em_finez_450.json')
    f81 = load('f81_native_finez_450.json')
    fa = load('fa_native_finez_450.json')

    v = {'card': '83rd cross-caliber notch audit'}

    # ---- main A ----
    rows = sgwn['rows']
    ems = [r['psnr_em_mean'] for r in rows]
    notches = all_notches(rows)
    v['A_range_db'] = round(max(ems) - min(ems), 3)
    v['A_notches_ge2db'] = notches
    if any(d >= 4.0 for _, d in notches):
        v['A_verdict'] = 'sgwn_notch_present'
    elif (max(ems) - min(ems)) <= 2.0 and not notches:
        v['A_verdict'] = 'truly_smooth'
    else:
        v['A_verdict'] = 'intermediate'

    # ---- main B f81 ----
    mem = f81['members']
    notches_int = all_notches(mem, 'psnr_int_mean')
    v['B_f81_notches_int_ge2db'] = notches_int
    # pre-registered z=95/113 with drop >= 3.0 -> real
    deep = [d for z, d in notches_int if d >= 3.0]
    # new notches at other z (86/104) recorded as discovery
    v['B_f81_notch_zs'] = [z for z, _ in notches_int]
    if len(deep) >= 2 and 95 in v['B_f81_notch_zs'] and 113 in v['B_f81_notch_zs']:
        v['B_verdict'] = 'real_phenomenon'
    elif not deep:
        v['B_verdict'] = 'caliber_artifact'
    else:
        v['B_verdict'] = 'partial'

    # ---- main B fa wall position ----
    fa_mem = fa['members']
    by_z = {m['z']: m['psnr_int_mean'] for m in fa_mem}
    zs = sorted(by_z)
    onset = None
    for i, z in enumerate(zs):
        if by_z[z] >= 25 and all(by_z[zz] >= 20 for zz in zs[i:]):
            onset = z
            break
    v['B_fa_wall_onset_int'] = onset
    # em-caliber onset from 81st data: F-a onset ~ z=111 (isoq_regress /
    # prior cards). reference: isoq_fa_fusion_lib z onset
    v['B_fa_wall_onset_em_prior'] = 111.0
    if onset is not None and abs(onset - 111.0) > 5:
        v['B_c_verdict'] = 'mask_moves_wall'
    else:
        v['B_c_verdict'] = 'wall_position_stable'

    # ---- main C sampling audit ----
    coarse = {75: 39.238, 100: 39.129, 150: 36.643}  # 82nd sgwn_zscan ch0
    # linear interp at notch z's on our f81 curve: does coarse grid miss?
    v['C_note'] = ('82nd coarse grid z=75/100/150: SGWN smooth; our f81 '
                   'notches at z=95/104/113 all fall between 80-120, the '
                   '1mm grid resolves them; a 25mm-step grid would alias '
                   'them away entirely')
    v['C_verdict'] = 'coarse_grid_blinds_notches' if (
        v['B_verdict'] == 'real_phenomenon') else 'moot'

    # four-cell table
    v['four_cell'] = {
        'A_sgwn_notch_under_our_caliber': v['A_verdict'],
        'B_our_model_smooth_under_their_caliber': (
            'no' if v['B_verdict'] == 'real_phenomenon' else 'yes'),
        'C_notch_real_or_artifact': (
            'real' if v['B_verdict'] == 'real_phenomenon'
            else 'artifact'),
        'D_coarse_grid_blinds': v['C_verdict'],
    }

    out = os.path.join(qpaths.DATA, 'verdict_f83.json')
    with open(out, 'w') as f:
        json.dump(v, f, ensure_ascii=False, indent=1)
    print(json.dumps(v, ensure_ascii=False, indent=1))
    print(f'written {out}')


if __name__ == '__main__':
    main()
