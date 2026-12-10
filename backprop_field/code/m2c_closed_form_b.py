# -*- coding: utf-8 -*-
"""m2c_closed_form_b.py — b = kappa * log(Cmax/C(2)) 闭式推导的数值回代（docs/44）。

推导链（欠额模型）：
  C(z) = Cmax - D(z)；实测欠额 D(z) 近似幂律 D ∝ z^(-beta_D)（24 图 r2 mean 0.864）。
  w(z) = D(z)/Cmax 时 b(z) = d logC/d logz = beta_D * w/(1-w)。
  log-log 窗口拟合 b_fit = beta_D * <w/(1-w)>；欠额幂律下 <w> ∝ w(2)，
  而 log(Cmax/C(2)) = -log(1-w(2)) ≈ w(2)(1+w(2)/2)，故
      b ≈ kappa * log(Cmax/C(2))，kappa = beta_D * <w>/w(2)。
  kappa 理论估计：beta_D(mean 1.111) * 窗口衰减因子 (1-75^-beta)/(beta*ln75) ≈ 0.23。

判据（2026-12-10 与用户商定）：合并 24 图 LOO-R2 >= 0.95 追平 log C(2) 经验基准。
输入：data/m1z_hill_across_images.json（发现集 12 图）+ data/m2a_confirm_c2.json（确认集 12 图）。
输出：data/m2c_closed_form_b.json。CPU only。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', 'data'))


def load(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as f:
        return json.load(f)


def loo_r2(x, y, intercept):
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        if intercept:
            A = np.vstack([x[m], np.ones(m.sum())]).T
            k, c = np.linalg.lstsq(A, y[m], rcond=None)[0]
            pred[i] = k * x[i] + c
        else:
            k = (x[m] * y[m]).sum() / (x[m] * x[m]).sum()
            pred[i] = k * x[i]
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_set(rows):
    b = np.array([r['b'] for r in rows])
    lg = np.array([np.log(r['Cmax'] / r['Cs'][0]) for r in rows])
    k = float((lg * b).sum() / (lg * lg).sum())
    r2 = float(1 - ((b - k * lg) ** 2).sum() / ((b - b.mean()) ** 2).sum())
    rng = np.random.RandomState(0)
    ks = []
    n = len(b)
    for _ in range(1000):
        idx = rng.randint(0, n, n)
        ks.append((lg[idx] * b[idx]).sum() / (lg[idx] * lg[idx]).sum())
    return k, float(np.std(ks)), r2, b, lg


m1z = load('m1z_hill_across_images.json')
m2a = load('m2a_confirm_c2.json')
zs = np.array(m1z['zs'])
lz = np.log(zs)
rows_all = m1z['rows'] + m2a['rows']

# ---- 欠额幂律检验 ----
beta_Ds, r2_Ds = [], []
for r in rows_all:
    C = np.array(r['Cs'])
    D = r['Cmax'] - C
    m = D > 1e-6
    k, c = np.polyfit(lz[m], np.log(D[m]), 1)
    pred = k * lz[m] + c
    r2 = 1 - ((np.log(D[m]) - pred) ** 2).sum() / ((np.log(D[m]) - np.log(D[m]).mean()) ** 2).sum()
    beta_Ds.append(-k)
    r2_Ds.append(r2)
beta_Ds = np.array(beta_Ds)
r2_Ds = np.array(r2_Ds)
beta_spec = np.array([r['beta'] for r in rows_all])

# ---- 闭式拟合（分集 + 合并 + 交叉） ----
k1, sd1, r2_1, b1, lg1 = fit_set(m1z['rows'])
k2, sd2, r2_2, b2, lg2 = fit_set(m2a['rows'])
B = np.concatenate([b1, b2])
LG = np.concatenate([lg1, lg2])
k_all = float((LG * B).sum() / (LG * LG).sum())
ss_tot = float(((B - B.mean()) ** 2).sum())
loo_closed = loo_r2(LG, B, False)
loo_baseline = loo_r2(np.log(np.array([r['Cs'][0] for r in rows_all])), B, True)
# 交叉预测
r2_cross_12 = float(1 - ((b2 - k1 * lg2) ** 2).sum() / ((b2 - b2.mean()) ** 2).sum())
r2_cross_21 = float(1 - ((b1 - k2 * lg1) ** 2).sum() / ((b1 - b1.mean()) ** 2).sum())

# ---- kappa 理论估计 ----
beta_D_mean = float(beta_Ds.mean())
win_factor = (1 - 75.0 ** (-beta_D_mean)) / (beta_D_mean * np.log(75.0))
kappa_theory = beta_D_mean * win_factor

out = {
    'card': 'T1f closed form: b = kappa * log(Cmax/C(2)), deficit power-law derivation (docs/45)',
    'prereg': '2026-12-10 与用户商定判据：合并 24 图 LOO-R2 >= 0.95 追平 log C(2) 基准',
    'verdict': 'PASS' if loo_closed >= 0.95 else 'FAIL',
    'kappa': {'fit_all': k_all, 'm1z_discovery': [k1, sd1], 'm2a_confirm': [k2, sd2],
              'theory_beta_D_x_window': kappa_theory,
              'theory_note': 'kappa = beta_D * (1-75^-beta_D)/(beta_D*ln75)，一阶近似'},
    'r2': {'m1z': r2_1, 'm2a': r2_2, 'cross_m1z_to_m2a': r2_cross_12,
           'cross_m2a_to_m1z': r2_cross_21, 'loo_closed_form': loo_closed,
           'loo_baseline_logC2_intercept': loo_baseline},
    'deficit_powerlaw': {'beta_D_mean': beta_D_mean, 'beta_D_sd': float(beta_Ds.std()),
                         'r2_mean': float(r2_Ds.mean()), 'r2_min': float(r2_Ds.min()),
                         'r_betaD_vs_beta_spec': float(np.corrcoef(beta_Ds, beta_spec)[0, 1])},
    'n_images': len(rows_all), 'zs': list(map(float, zs)),
}
path = os.path.join(DATA, 'm2c_closed_form_b.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('written', path)
print(json.dumps(out, ensure_ascii=False, indent=2))
