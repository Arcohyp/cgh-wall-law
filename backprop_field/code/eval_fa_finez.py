"""eval_fa_finez.py -- [77th card] fine z-scan of the F-a checkpoint at
450 nm: is the cliff a training-coverage wall or an input-representation
wall?

The C1 grid brackets the onset with its two nearest points only:
z=110 (q=49,500, em 11.88) broken vs z=120 (q=54,000, em 30.60) healthy --
an open interval that CONTAINS F-a's training floor q=52,250 (z~116.1).
This card scans z=111..119 at 1 mm granularity under the verbatim C1
caliber (60 imgs idx 801-860, lib kernels, sqrt amplitude, zero
init_phase, dual readout; em is the primary caliber).

Registered in docs/05 (77th card; 补遗 #1 timing amendment: concurrent with
F-b, full scan ~1 min GPU).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import qpaths  # noqa: F401  sys.path bootstrap
import isoz_config as cfg
from net_probe import psnr_amplitude, VALID_PATH  # single source of truth
from tools import loadimage
from propagation_ASM import propagation_ASM
from eval_isoq_r2 import make_kernel, build_model

DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir,
    'experiments', 'fa_fusion_s42', 'colorcond_best.pth')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='rfield',
                    choices=['rfield', 'rfield_nocond', 'freq', 'sgwn'])
    ap.add_argument('--kernel', default='lib',
                    choices=['lib', 'exact', 'gaugefree'])
    ap.add_argument('--model-path', default=DEFAULT_MODEL)
    ap.add_argument('--tag', default='fa_finez_450')
    ap.add_argument('--out', default=None)
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--num-samples', type=int, default=60)
    ap.add_argument('--z-list', nargs='+', type=float,
                    default=[float(z) for z in range(111, 120)])
    ap.add_argument('--wl', type=float, default=450.0)
    ap.add_argument('--onset-threshold', type=float, default=25.0)
    ap.add_argument('--n', type=int, default=cfg.N)
    ap.add_argument('--m', type=int, default=cfg.M)
    ap.add_argument('--pitch', type=float, default=cfg.PITCH_MM)
    ap.add_argument('--n-freqs', type=int, default=16)
    ap.add_argument('--cond-dim', type=int, default=64)
    ap.add_argument('--base-res', type=int, default=128)
    ap.add_argument('--progress', action='store_true')
    args = ap.parse_args()

    qpaths.ensure_dirs()
    args.out = args.out or os.path.join(qpaths.DATA, f'isoq_{args.tag}.json')
    device = torch.device(f'cuda:{args.device_id}')

    model = build_model(args.arch, args, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'[{args.tag}] arch={args.arch} kernel={args.kernel} params={n_par:,} '
          f'z={args.z_list} wl={args.wl}nm device=cuda:{args.device_id}',
          flush=True)

    kern = make_kernel(args.kernel, args.n, args.m, args.pitch, device)
    init_phase = torch.zeros(1, 1, args.n, args.m, device=device)
    wl = args.wl * 1e-6
    ks = [kern(z, args.wl) for z in args.z_list]

    n_img = args.num_samples
    psnrs = [[0.0] * n_img for _ in args.z_list]
    psnrs_em = [[0.0] * n_img for _ in args.z_list]

    t0 = time.time()
    for img_i in range(n_img):
        idx = 801 + img_i
        img = loadimage(VALID_PATH, idx, channel=2, flip=0, m=args.m, n=args.n,
                        convert=True, cuda=False)
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        target_amp = torch.sqrt(img).view(1, 1, args.n, args.m).float().to(device)
        with torch.no_grad():
            for zi, z in enumerate(args.z_list):
                Hf, Hb = ks[zi]
                ph, _ = model(target_amp, init_phase, z, False, args.pitch,
                              wl, Hf)
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                rc = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                     feature_size=[args.pitch, args.pitch],
                                     wavelength=wl, precomped_H=Hb)
                rec_amp = torch.abs(rc)
                psnrs[zi][img_i] = psnr_amplitude(rec_amp, target_amp)
                coef = torch.sum(target_amp ** 2) / torch.sum(rec_amp ** 2)
                psnrs_em[zi][img_i] = psnr_amplitude(
                    rec_amp * torch.sqrt(coef), target_amp)
        if args.progress and (img_i + 1) % 10 == 0:
            print(f'    img {img_i + 1}/{n_img} ({time.time() - t0:.0f}s)',
                  flush=True)

    del ks
    torch.cuda.empty_cache()

    members = []
    for zi, z in enumerate(args.z_list):
        arr = np.array(psnrs[zi])
        arr_em = np.array(psnrs_em[zi])
        members.append({
            'z': z, 'wl_nm': args.wl, 'q': z * args.wl,
            'psnr_mean': float(arr.mean()), 'psnr_std': float(arr.std()),
            'psnr_em_mean': float(arr_em.mean()),
            'psnr_em_std': float(arr_em.std()),
            'psnr_per_image': psnrs[zi],
            'psnr_em_per_image': psnrs_em[zi],
        })

    em_means = [m['psnr_em_mean'] for m in members]
    onset_z = next((members[i]['z'] for i, v in enumerate(em_means)
                    if v >= args.onset_threshold), None)
    out = {
        'tag': args.tag, 'arch': args.arch, 'kernel': args.kernel,
        'model_path': args.model_path, 'params': n_par,
        'num_samples': n_img, 'n': args.n, 'm': args.m, 'pitch': args.pitch,
        'valid_path': VALID_PATH, 'wl_nm': args.wl,
        'z_list': args.z_list, 'onset_threshold': args.onset_threshold,
        'onset_z': onset_z,
        'all_above_threshold': bool(all(v >= args.onset_threshold
                                        for v in em_means)),
        'members': members,
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('[' + args.tag + '] em per z: '
          + ' '.join(f'z{m["z"]:.0f}={m["psnr_em_mean"]:.2f}' for m in members),
          flush=True)
    print(f'[{args.tag}] onset_z (em >= {args.onset_threshold}) = {onset_z}',
          flush=True)
    print(f'[{args.tag}] saved {args.out}  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
