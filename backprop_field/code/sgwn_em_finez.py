"""sgwn_em_finez.py -- [83rd card, main A] fine z-scan of the RELEASED
SGWN-Encoder dataset_free checkpoint in OUR em-PSNR caliber, on the 81st
1-mm fine grid, to test whether ITS curve has the same narrow notches
(z=95/113 style) that our f81_deepband showed at 450 nm.

Recipe (pre-registered, docs/05 83rd):
  image handling: THEIRS verbatim (cv2 BGR channel 0 = 450nm, resize to
    2160x3840, uint8) -- model+image pair stays intact, only the RULER
    changes to ours.
  propagation: THEIR Optics class (band_limit=True default, Matsushima
    moving mask) -- same as their predict; sgwn_zscan.py precedent (82nd).
  readout: OUR em caliber on the continuous complex field:
      rec_u = prop_fwd(phs - grating)
      rec_amp = |rec_u|
      coef = sum(target_amp^2)/sum(rec_amp^2)     [energy-matched]
      em_psnr = psnr_amplitude(rec_amp * sqrt(coef), target_amp)
    where target_amp = sqrt(img/255).  ALSO record their native uint8
    intensity PSNR (data_range=255, same-image coefficient) so the same
    JSON shows both rulers side by side.

Grid: z = 80..120 mm @ 450 nm, 1 mm (81st deepband grid), plus the
77th cliff grid 111..119 as sanity anchor.  n images = 10 (their harness
native count, 82nd precedent).

Output: data/sgwn_em_finez_450.json
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as sk_psnr

import qpaths  # noqa: F401  sys.path bootstrap
from net_probe import psnr_amplitude  # our ruler, single source of truth

SGWN_REPO = '/mnt/sdb/<USER>/hologram_task/sgwn_repo'
sys.path.insert(0, SGWN_REPO)

import hyperparams  # noqa: E402
from Optics import Optics  # noqa: E402
from checkpoint_utils import load_phase_model  # noqa: E402

CKPT = os.path.join(SGWN_REPO, 'checkpoints', 'sgwn_encoder_dataset_free')
VALID_PATH = qpaths.VALID_PATH
N, M = 2160, 3840
CHANNEL = 0  # their BGR channel 0 = 450 nm
WL_NM = 450

# 81st deepband fine grid + 77th cliff anchor (dedup, sorted)
ZS_MM = sorted(set(range(80, 121)) | set(range(111, 120)))


def load_gray(idx):
    """Their predict.py image handling, verbatim: cv2 BGR ch0 + resize."""
    path = os.path.join(VALID_PATH, f'{idx:04d}.png')
    img = cv2.imread(path)[:, :, CHANNEL]
    if img.shape[0] != N or img.shape[1] != M:
        img = cv2.resize(img, (M, N))
    return img  # uint8 (N, M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-samples', type=int, default=10)
    ap.add_argument('--device-id', type=int, default=0)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.device_id}')
    hyperparams.Hyperparams.device = device
    qpaths.ensure_dirs()

    model = load_phase_model(CKPT, device=device)
    one = torch.tensor(1.0 + 0j, device=device)

    imgs = [load_gray(801 + i) for i in range(args.num_samples)]
    amps = []
    for img in imgs:
        image = img.astype(np.float32) / 255
        amps.append(torch.from_numpy(np.sqrt(image)).view(1, 1, N, M).to(device))

    rows = []
    t0 = time.time()
    for z in ZS_MM:
        op = Optics(channel=CHANNEL, first_z=z * 1e-3, delta_z=0.005,
                    layer_num=1)
        ps_em, ps_int = [], []
        for img, amp in zip(imgs, amps):
            with torch.no_grad():
                u = torch.polar(amp, torch.zeros_like(amp))
                u = op.prop_asm(op.h_backward_s, one, u0=u)
                u = u / torch.max(torch.abs(u))
                phs = model(u)
                phs = phs - op.phase_grating
                rec_u = op.prop_asm(op.h_forward_s, one, phs_in=phs)
            rec_amp = torch.abs(rec_u)
            # our em ruler (energy-matched amplitude PSNR)
            coef = torch.sum(amp ** 2) / torch.sum(rec_amp ** 2)
            ps_em.append(psnr_amplitude(rec_amp * torch.sqrt(coef), amp))
            # their native uint8 intensity ruler (same JSON, both rulers)
            rec_ints = rec_amp ** 2
            rec_u8 = (rec_ints * coef * 255).round().squeeze().cpu().numpy()
            rec_u8 = rec_u8.clip(0, 255).astype(np.uint8)
            ps_int.append(float(sk_psnr(img, rec_u8, data_range=255)))
        rows.append({'z': z, 'wl_nm': WL_NM,
                     'psnr_em_mean': round(float(np.mean(ps_em)), 3),
                     'psnr_em_std': round(float(np.std(ps_em)), 3),
                     'psnr_int_mean': round(float(np.mean(ps_int)), 3),
                     'psnr_int_std': round(float(np.std(ps_int)), 3),
                     'psnr_em_per_image': [round(v, 2) for v in ps_em]})
        print(f'z={z:6.1f}  em {rows[-1]["psnr_em_mean"]:6.2f}  '
              f'int {rows[-1]["psnr_int_mean"]:6.2f}', flush=True)
        del op
        torch.cuda.empty_cache()

    out = {'model': 'sgwn_encoder_dataset_free (released ckpt, TPN_R+Hardtanh)',
           'card': '83rd main A',
           'pipeline': 'their image handling + their Optics (band_limit=True '
                       'Matsushima moving mask), dual readout: our em-PSNR '
                       '(energy-matched amplitude) + their native uint8 '
                       'intensity PSNR',
           'n': N, 'm': M, 'pitch_um': 3.6, 'wl_nm': WL_NM,
           'num_samples': args.num_samples,
           'zs_mm': ZS_MM, 'rows': rows,
           'elapsed_s': round(time.time() - t0, 1)}
    opath = os.path.join(qpaths.DATA, 'sgwn_em_finez_450.json')
    with open(opath, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'written {opath}')


if __name__ == '__main__':
    main()
