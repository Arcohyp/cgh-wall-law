# -*- coding: utf-8 -*-
"""f81_pt_crossval.py -- [81st card, arm B] point-specialist coverage-radius
matrix: each specialist evaluated at its training point, neighbours
(z +-4 / +-8 mm), and across wl (520 / 638) at the training z.

Caliber verbatim C1: 60 imgs idx 801-860, lib kernels, sqrt amplitude,
zero init_phase, em primary readout. 12 imgs per z point (801-812) are
also reported as the P0i-comparable fast readout; the 60-img number is
the primary caliber (registered).

Usage:
  python f81_pt_crossval.py --pt experiments/f81_pt90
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
from rfield_model import RFieldFreqCondModel

N, M, PITCH = 2160, 3840, 0.0036


def em_psnr_from_amp(rec_amp, target_amp):
    coef = torch.sum(target_amp ** 2) / torch.sum(rec_amp ** 2)
    return psnr_amplitude(rec_amp * torch.sqrt(coef), target_amp)


def to_amp(img, device):
    if not isinstance(img, torch.Tensor):
        img = torch.from_numpy(np.asarray(img))
    return torch.sqrt(img.float()).view(1, 1, N, M).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', required=True, help='specialist dir (best.pth)')
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--num-samples', type=int, default=60)
    ap.add_argument('--dz', nargs='+', type=float,
                    default=[-8, -5, -4, 0, 4, 5, 8])
    ap.add_argument('--wl-cross', nargs='+', type=float,
                    default=[520.0, 638.0])
    args = ap.parse_args()

    ck = torch.load(os.path.join(args.pt, 'best.pth'),
                    map_location='cpu', weights_only=False)
    z_train = float(ck['z']); wl_train = float(ck['wl_nm'])
    device = torch.device(f'cuda:{args.device_id}')

    model = RFieldFreqCondModel(n_freqs=16, cond_dim=64, base_res=128,
                                radial_len=128).to(device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval()

    imgs = {i: to_amp(loadimage(VALID_PATH, i, channel=2, flip=0, m=M,
                                n=N, convert=True, cuda=False), device)
            for i in range(801, 801 + args.num_samples)}

    rows = []
    for dz in args.dz:
        z = z_train + dz
        wl_nm = wl_train
        Hf, Hb = compute_asm_kernels(N, M, PITCH, wl_nm * 1e-6, z, device)
        init_phase = torch.zeros(1, 1, N, M, device=device)
        ps = []
        with torch.no_grad():
            for tgt in imgs.values():
                ph, _ = model(tgt, init_phase, z, False, PITCH, wl_nm, Hf)
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                from propagation_ASM import propagation_ASM
                rec = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                      feature_size=[PITCH, PITCH],
                                      wavelength=wl_nm * 1e-6,
                                      precomped_H=Hb)
                ps.append(float(em_psnr_from_amp(torch.abs(rec), tgt)))
        rows.append({'z': z, 'dz': dz, 'wl_nm': wl_nm,
                     'em_psnr_60img': float(np.mean(ps)),
                     'em_psnr_12img': float(np.mean(ps[:12]))})
        print(f"z={z:.0f} wl={wl_nm:.0f} dz={dz:+.0f} "
              f"em60={rows[-1]['em_psnr_60img']:.2f} "
              f"em12={rows[-1]['em_psnr_12img']:.2f}", flush=True)

    for wl_nm in args.wl_cross:
        z = z_train
        Hf, Hb = compute_asm_kernels(N, M, PITCH, wl_nm * 1e-6, z, device)
        init_phase = torch.zeros(1, 1, N, M, device=device)
        ps = []
        with torch.no_grad():
            for tgt in imgs.values():
                ph, _ = model(tgt, init_phase, z, False, PITCH, wl_nm, Hf)
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                from propagation_ASM import propagation_ASM
                rec = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                      feature_size=[PITCH, PITCH],
                                      wavelength=wl_nm * 1e-6,
                                      precomped_H=Hb)
                ps.append(float(em_psnr_from_amp(torch.abs(rec), tgt)))
        rows.append({'z': z, 'dz': 0.0, 'wl_nm': wl_nm,
                     'em_psnr_60img': float(np.mean(ps)),
                     'em_psnr_12img': float(np.mean(ps[:12]))})
        print(f"z={z:.0f} wl={wl_nm:.0f} cross em60="
              f"{rows[-1]['em_psnr_60img']:.2f}", flush=True)

    out = {'card': 'f81', 'arm': 'B', 'pt_dir': args.pt,
           'z_train': z_train, 'wl_train': wl_train,
           'best_val_em_psnr_train': float(ck['val_em_psnr']),
           'rows': rows, 'num_samples': args.num_samples}
    out_path = os.path.join(qpaths.DATA,
                            f'f81_pt{int(z_train)}_crossval.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'written {out_path}')


if __name__ == '__main__':
    main()
