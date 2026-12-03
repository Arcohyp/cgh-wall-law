# -*- coding: utf-8 -*-
"""f81_adam_anchor.py -- [81st card] per-point Adam K=200 upper-bound
anchor at the 8 deep-zone grid points (caliber verbatim P0h/P0i stage 1:
zero-phase init, em-MSE loss, per-image optimization, no padding operator
-- linear_conv=False).

Registered purpose (docs/05 81st): verify operator health q >= 36k
(P0h conclusion re-check). If any point reads < 25 the operator itself
is pathological there and delivery needs a different operator caliber.

Usage: python f81_adam_anchor.py --device-id 3
"""
import argparse
import json
import os

import numpy as np
import torch

import qpaths  # noqa: F401
from net_probe import psnr_amplitude, VALID_PATH
from tools import loadimage
from stage1_train import compute_asm_kernels
from p0i_gen_adam_targets import load_train

N, M, PITCH = 2160, 3840, 0.0036
WL = 450.0
Z_LIST = [78, 82, 86, 90, 95, 100, 105, 110]
K = 200
LR = 0.05
IMG_IDS = [801, 803, 805, 807, 809, 811]  # 6 imgs per point (speed)


def em_mse_grad(rec_amp, target_amp):
    coef = torch.sum(target_amp ** 2) / torch.sum(rec_amp ** 2)
    ra = rec_amp * torch.sqrt(coef)
    import torch.nn as nn
    return nn.functional.mse_loss(ra, target_amp), coef


def to_amp(img, device):
    if not isinstance(img, torch.Tensor):
        img = torch.from_numpy(np.asarray(img))
    return torch.sqrt(img.float()).view(1, 1, N, M).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device-id', type=int, default=3)
    ap.add_argument('--k', type=int, default=K)
    ap.add_argument('--img-ids', nargs='+', type=int, default=IMG_IDS)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.device_id}')

    results = []
    for z in Z_LIST:
        wl = WL * 1e-6
        Hf, Hb = compute_asm_kernels(N, M, PITCH, wl, z, device)
        ps = []
        for iid in args.img_ids:
            img = loadimage(VALID_PATH, iid, channel=2, flip=0, m=M, n=N,
                            convert=True, cuda=False)
            tgt = to_amp(img, device)
            ph = torch.zeros(1, 1, N, M, device=device, requires_grad=True)
            opt = torch.optim.Adam([ph], lr=LR)
            for k in range(args.k):
                opt.zero_grad()
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                from propagation_ASM import propagation_ASM
                rec = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                      feature_size=[PITCH, PITCH],
                                      wavelength=wl, precomped_H=Hb)
                ra = torch.abs(rec)
                loss, _ = em_mse_grad(ra, tgt)
                loss.backward()
                opt.step()
            with torch.no_grad():
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                from propagation_ASM import propagation_ASM
                rec = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                      feature_size=[PITCH, PITCH],
                                      wavelength=wl, precomped_H=Hb)
                coef = torch.sum(tgt ** 2) / torch.sum(torch.abs(rec) ** 2)
                ps.append(float(psnr_amplitude(
                    torch.abs(rec) * torch.sqrt(coef), tgt)))
        results.append({'z': z, 'wl_nm': WL, 'k': args.k,
                        'img_ids': args.img_ids,
                        'mean_em_psnr': float(np.mean(ps)),
                        'per_img': ps})
        print(f'z={z} Adam K={args.k} em-PSNR {np.mean(ps):.2f}',
              flush=True)

    out = {'card': 'f81', 'role': 'adam_anchor', 'k': args.k,
           'lr': LR, 'results': results}
    with open(os.path.join(qpaths.DATA, 'f81_adam_anchor.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('written f81_adam_anchor.json')


if __name__ == '__main__':
    main()
