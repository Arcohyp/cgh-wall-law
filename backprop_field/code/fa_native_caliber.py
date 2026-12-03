"""fa_native_caliber.py -- [83rd card, main B] fine z-scan of OUR models
(f81_deepband and F-a) under THEIR native Trainer.evaluate caliber, on the
81st 1-mm fine grid, to test whether OUR z=95/113 notches survive their
ruler (uint8 intensity PSNR, data_range=255, per-image brightness
coefficient) or wash out.

Recipe (pre-registered, docs/05 83rd):
  model + image handling: OURS verbatim (loadimage crop, 60 imgs idx
    801-860, sqrt amplitude, zero init_phase, lib kernels) -- the
    model+image pair stays intact, only the RULER changes to theirs.
  propagation: OUR propagation_ASM with OUR lib kernels (identical to
    eval_fa_finez.py) -- the pair's physics stays on our side.
  readout: THEIRS verbatim from Trainer.evaluate:
      rec_ints = |rec_u|^2
      coef_i = sum(target_ints)/sum(rec_ints)      [brightness match,
                                                    per image]
      rec_u8 = round(clip(rec_ints * coef_i * 255)) ; uint8
      psnr_int = skimage.psnr(img_u8, rec_u8, data_range=255)
    where target_ints = img/255 (float) and img_u8 = original uint8.
    NOTE their coefficient matches INTENSITY sums; ours em matches
    AMPLITUDE energy. Their PSNR is on uint8 grid; ours on float field.
    Both readouts recorded per z (em kept as the cross-reference column).

Grid: z = 80..120 mm @ 450 nm 1mm (81st deepband grid).  60 images.
Arms: --model f81_deepband (81st winner, crosses the wall) and --model fa
(F-a control, expected to hit ITS wall at z~125 training-band edge).

Output: data/f81_native_finez_450.json / data/fa_native_finez_450.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as sk_psnr

import qpaths  # noqa: F401  sys.path bootstrap
from net_probe import VALID_PATH, psnr_amplitude  # our ruler for cross-ref
from tools import loadimage
from propagation_ASM import propagation_ASM
from eval_isoq_r2 import build_model, make_kernel

F81_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir,
    'experiments', 'f81_deepband_s42', 'colorcond_best.pth')
FA_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir,
    'experiments', 'fa_fusion_s42', 'colorcond_best.pth')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['f81', 'fa'], default='f81')
    ap.add_argument('--arch', default='rfield')
    ap.add_argument('--kernel', default='lib')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--num-samples', type=int, default=60)
    ap.add_argument('--z-list', nargs='+', type=float,
                    default=[float(z) for z in range(80, 121)])
    ap.add_argument('--wl', type=float, default=450.0)
    ap.add_argument('--n-freqs', type=int, default=16)
    ap.add_argument('--cond-dim', type=int, default=64)
    ap.add_argument('--base-res', type=int, default=128)
    args = ap.parse_args()

    qpaths.ensure_dirs()
    model_path = F81_MODEL if args.model == 'f81' else FA_MODEL
    args.model_path = model_path
    args.tag = args.tag or f'{args.model}_native_finez_450'
    args.out = os.path.join(qpaths.DATA, f'{args.tag}.json')
    device = torch.device(f'cuda:{args.device_id}')

    model = build_model(args.arch, args, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'[{args.tag}] model={args.model} arch={args.arch} params={n_par:,} '
          f'z=80..120 wl={args.wl} device=cuda:{args.device_id}', flush=True)

    kern = make_kernel(args.kernel, 2160, 3840, 0.0036, device)
    init_phase = torch.zeros(1, 1, 2160, 3840, device=device)
    wl = args.wl * 1e-6
    ks = [kern(z, args.wl) for z in args.z_list]

    n_img = args.num_samples
    ps_int = [[0.0] * n_img for _ in args.z_list]
    ps_em = [[0.0] * n_img for _ in args.z_list]

    t0 = time.time()
    for img_i in range(n_img):
        idx = 801 + img_i
        img = loadimage(VALID_PATH, idx, channel=2, flip=0, m=3840, n=2160,
                        convert=True, cuda=False)
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        # uint8 target image, their caliber reference (their img is uint8;
        # ours loadimage returns float [0,1] -- re-quantize to uint8 for the
        # uint8 PSNR, same as their evaluate does with img.astype(uint8))
        img_u8 = (img.squeeze().numpy() * 255).round().clip(0, 255).astype(np.uint8)
        target_amp = torch.sqrt(img).view(1, 1, 2160, 3840).float().to(device)
        target_ints = torch.from_numpy(
            img_u8.astype(np.float32) / 255).to(device)
        with torch.no_grad():
            for zi, z in enumerate(args.z_list):
                Hf, Hb = ks[zi]
                ph, _ = model(target_amp, init_phase, z, False, 0.0036,
                              wl, Hf)
                slm = torch.complex(torch.cos(ph), torch.sin(ph))
                rc = propagation_ASM(u_in=slm, z=-z, linear_conv=False,
                                     feature_size=[0.0036, 0.0036],
                                     wavelength=wl, precomped_H=Hb)
                rec_amp = torch.abs(rc)
                rec_ints = rec_amp ** 2
                # THEIR ruler: per-image brightness coefficient on intensity
                coef = torch.sum(target_ints) / torch.sum(rec_ints)
                rec_u8 = (rec_ints * coef * 255).round().squeeze().cpu().numpy()
                rec_u8 = rec_u8.clip(0, 255).astype(np.uint8)
                ps_int[zi][img_i] = float(
                    sk_psnr(img_u8, rec_u8, data_range=255))
                # OUR ruler (cross-ref column, same as eval_fa_finez)
                coef_a = torch.sum(target_amp ** 2) / torch.sum(rec_amp ** 2)
                ps_em[zi][img_i] = psnr_amplitude(
                    rec_amp * torch.sqrt(coef_a), target_amp)
        if (img_i + 1) % 10 == 0:
            print(f'    img {img_i + 1}/{n_img} ({time.time() - t0:.0f}s)',
                  flush=True)

    del ks
    torch.cuda.empty_cache()

    members = []
    for zi, z in enumerate(args.z_list):
        arr_int = np.array(ps_int[zi])
        arr_em = np.array(ps_em[zi])
        members.append({
            'z': z, 'wl_nm': args.wl,
            'psnr_int_mean': round(float(arr_int.mean()), 3),
            'psnr_int_std': round(float(arr_int.std()), 3),
            'psnr_em_mean': round(float(arr_em.mean()), 3),
            'psnr_em_std': round(float(arr_em.std()), 3),
            'psnr_int_per_image': [round(v, 2) for v in ps_int[zi]],
            'psnr_em_per_image': [round(v, 2) for v in ps_em[zi]]})
        print(f'z={z:6.1f} int {members[-1]["psnr_int_mean"]:6.2f} '
              f'em {members[-1]["psnr_em_mean"]:6.2f}', flush=True)

    out = {'tag': args.tag, 'card': '83rd main B', 'model': args.model,
           'arch': args.arch, 'kernel': args.kernel,
           'model_path': model_path, 'params': n_par,
           'num_samples': n_img,
           'pipeline': 'our model + our images + our kernels; THEIR readout '
                       '(uint8 intensity PSNR data_range=255, per-image '
                       'intensity-brightness coefficient); em cross-ref kept',
           'n': 2160, 'm': 3840, 'pitch': 0.0036,
           'wl_nm': args.wl, 'z_list': args.z_list, 'members': members,
           'elapsed_s': round(time.time() - t0, 1)}
    with open(args.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'written {args.out}')


if __name__ == '__main__':
    main()
