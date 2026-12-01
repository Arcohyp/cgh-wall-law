# -*- coding: utf-8 -*-
# r80 blog builder: all numbers injected from data/*.json (family rule 4).
# Chinese tech-blog, story-driven, experiment IDs retired from the main text
# (they only live in hover provenance + appendix trace table).
import json, os, sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
def load(name):
    with open(os.path.join(D, name), encoding='utf-8') as f:
        return json.load(f)

# ---------------- shared formulas ----------------
BAND_Z = (145.0, 205.0); BAND_WL = (440.0, 650.0)
def pooled(path):
    d = load(path)
    vals = [m['psnr_em_mean'] for g, grp in d['groups'].items() for m in grp['members']
            if BAND_Z[0] <= m['z'] <= BAND_Z[1] and BAND_WL[0] <= m['wl_nm'] <= BAND_WL[1]]
    return sum(vals)/len(vals), len(vals)

# ---------------- backprop line ----------------
fa_band, fa_n = pooled('isoq_fa_fusion_lib.json')            # F-a circular 20k
qext_band, qext_n = pooled('isoq_fa_qext_lib.json')          # 79th
fresh_band, fresh_n = pooled('isoq_fa_fresh_lib.json')       # F-e fresh
clip_band, clip_n = pooled('isoq_fa_qclip_lib.json' if os.path.exists(os.path.join(D,'isoq_fa_qclip_lib.json')) else 'isoq_fa_clip_lib.json')

qstar = 56250.0    # nearscan_m3_blue anchor q_wall (family band 56250-57420)
qext_qmin = 36000.0

# deep-zone direct reads (z<=110 on 450nm curve)
def deep_read(path, zmax=110):
    d = load(path)
    pts = {m['z']: m['psnr_em_mean'] for m in d['members']}
    return [pts[z] for z in (90, 100, 110) if z in pts]
fa_deep450 = deep_read('isoq_fa_finez_450.json')      # [z90, z100, z110]
qext_deep450 = deep_read('isoq_fa_qext_finez_450.json')

def onset_of(path):
    d = load(path)
    return d.get('onset_z')
onsets = {wl: onset_of('isoq_fa_qext_finez_%d.json' % wl) for wl in (450, 520, 638)}

# SGWN frozen/honest mask gap
p0g = load('p0g_kernel_attribution.json')
# find frozen vs honest
sgwn_gap = p0g  # keep raw for template extraction

# p0i specialist deep reads
p0i = load('p0i_eval_direct.json')

# ---------------- qcond line ----------------
loo = load('qwall_loo_validation.json')
loo_arms = loo['arms_all']
loo_pass = sum(1 for a in loo['device_leg_loo'] if a['pass'])
loo_total = len(loo['device_leg_loo'])
kappa_med = loo['kappa_revm3_median']
kappa_cons = loo['kappa_conservative_smallpitch']

import statistics
kappas = [a['kappa'] for a in loo_arms if a.get('kappa') is not None and a.get('family') == 'revm3']
family_band = loo['family_band_q_nm_mm']

bw = load('bandwidth_robust_verdict.json')
arms = bw.get('arms_recomputed')
# arms_recomputed schema: dict keyed 'z100.0_train0.1' -> {z_mm, sigma_train_nm, mean{sigma: psnr}}
def rd(z_mm, sigma_train, sigma_eval):
    a = arms.get('z%.1f_train%s' % (z_mm, sigma_train))
    if a is None: return None
    r = a.get('mean', {})
    return r.get('%.1f' % sigma_eval, r.get(sigma_eval))
m100_01 = rd(100.0, 0.1, 0.1); m100_10 = rd(100.0, 1.0, 1.0)
m150_01 = rd(150.0, 0.1, 0.1); m150_10 = rd(150.0, 1.0, 1.0)
m100_00 = rd(100.0, 0.1, 0.0); m150_00 = rd(150.0, 0.1, 0.0)
x100_10 = rd(100.0, 0.1, 1.0); x150_10 = rd(150.0, 0.1, 1.0)
x100_01 = rd(100.0, 1.0, 0.1); x150_01 = rd(150.0, 1.0, 0.1)

# speed (deployment_ms entries are dicts: {mean_ms, std_ms, n})
sp = load('speed_anchor_probe_packed.json')
per_z = sp.get('per_z', {})
v = per_z.get('z100', {})
dm = v.get('deployment_ms', {})
def ms(key):
    e = dm.get(key, {})
    return e.get('mean_ms') if isinstance(e, dict) else e
s167 = ms('2w_forward_plus_adamK20'); s_bank = ms('bank_direct_one_forward'); s_K200 = ms('forward_plus_adamK200')
speedups = sp.get('speedup_vs_native', {}).get('z100', {})
fwd_x = speedups.get('forward_x'); adam_x = speedups.get('adam_per_step_x'); k20_x = speedups.get('two_w_K20_x')
qual_anchor = sp.get('native_quality_anchor_db'); dmax = v.get('quality_vs_native_anchor_max_abs_d_db')
v150 = per_z.get('z150', {}); dm150 = v150.get('deployment_ms', {})
s167b = dm150.get('2w_forward_plus_adamK20', {}).get('mean_ms'); s_K200b = dm150.get('forward_plus_adamK200', {}).get('mean_ms')

# q* derivation
qstar_N, qstar_pitch_mm, qstar_wl = 3840, 0.0036, 0.000000450
q_derived = qstar_N * qstar_pitch_mm**2 / qstar_wl / 1000  # nm*mm
q_derived = qstar_N * qstar_pitch_mm**2 / (qstar_wl) / 1000.0

print('FA band pooled: %.3f (n=%d)' % (fa_band, fa_n))
print('QEXT band pooled: %.3f (n=%d)' % (qext_band, qext_n))
print('FRESH band pooled: %.3f (n=%1d)' % (fresh_band, fresh_n))
print('CLIP band pooled: %.3f (n=%d)' % (clip_band, clip_n))
print('FA deep450 (z=90/100/110):', [round(x,2) for x in fa_deep450] if fa_deep450 else 'EMPTY - check pts keys')
print('QEXT deep450:', [round(x,2) for x in qext_deep450])
print('onsets:', onsets)
print('LOO pass: %d/%d, kappa median %.4f, conservative %.3f' % (loo_pass, loo_total, kappa_med, kappa_cons))
print('family band q:', family_band)
print('matched: m100 %.2f/%.2f m150 %.2f/%.2f | mono: %.2f/%.2f | mismatch: %.2f/%.2f & %.2f/%.2f' % (m100_01, m100_10, m150_01, m150_10, m100_00, m150_00, x100_10, x150_10, x100_01, x150_01))
print('speed: K20=%.1f ms, bank=%.1f ms, K200=%.1f ms; speedup fwd %.2fx adam %.2fx K20 %.2fx; dmax %.4f' % (s167, s_bank, s_K200, fwd_x, adam_x, k20_x, dmax))
print('q derived: %.1f nm*mm' % q_derived)
PY = None
