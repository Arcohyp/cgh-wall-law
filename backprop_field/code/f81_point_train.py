# -*- coding: utf-8 -*-
"""f81_point_train.py -- [81st card, arm B] point-specialist training:

generalizes p0i_train.py --arm direct (75th card) from the single z=95
anchor to an arbitrary deep-zone grid point. Same arch / data / budget /
loss / seed as P0i direct arm VERBATIM (RFieldFreqCondModel 85,588 params,
12 ep x 800 steps, Adam 2e-4, StepLR(4000, 0.5), em loss 2*MSE + 1*NPCC);
only (z, wl) changes.

Registered in docs/05 (81st card, arm B). Evaluation of the library is a
separate step (cross-val: neighbour generalization z+-4/+-8 and wl 520/638).

Usage:
  python f81_point_train.py --z 90 --wl 450 --out experiments/f81_pt90
"""
import argparse
import json
import os
import random

import numpy as np
import torch

import qpaths  # noqa: F401
from net_probe import psnr_amplitude, VALID_PATH
from tools import loadimage
from stage1_train import compute_asm_kernels, reconstruct
from train_colorcond import npcc_loss
from rfield_model import RFieldFreqCondModel
from p0i_gen_adam_targets import load_train

N, M, PITCH = 2160, 3840, 0.0036
EPOCHS = 12
VAL_IDS = list(range(801, 813))
TRAIN_PROBE_IDS = list(range(1, 13))


def em_mse(recon_amp, target_amp):
    import torch.nn as nn
    coef = torch.sum(target_amp ** 2) / torch.sum(recon_amp ** 2)
    return nn.functional.mse_loss(recon_amp * torch.sqrt(coef), target_amp)


def to_amp(img, device):
    if not isinstance(img, torch.Tensor):
        img = torch.from_numpy(np.asarray(img))
    return torch.sqrt(img.float()).view(1, 1, N, M).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--z', type=float, required=True)
    ap.add_argument('--wl', type=float, default=450.0)
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--steps-per-epoch', type=int, default=800)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    out_dir = args.out or f'./experiments/f81_pt{int(args.z)}'
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(f'cuda:{args.device_id}')
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    wl = args.wl * 1e-6
    Hf, Hb = compute_asm_kernels(N, M, PITCH, wl, args.z, device)
    init_phase = torch.zeros(1, 1, N, M, device=device)

    model = RFieldFreqCondModel(n_freqs=16, cond_dim=64, base_res=128,
                                radial_len=128).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'params: {n_par} (expect 85,588)')
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4000,
                                            gamma=0.5)

    val_imgs = {i: to_amp(loadimage(VALID_PATH, i, channel=2, flip=0, m=M,
                                    n=N, convert=True, cuda=False), device)
                for i in VAL_IDS}
    train_probe = {i: to_amp(load_train(i), device) for i in TRAIN_PROBE_IDS}

    def recon_empsnr(tgt, z_eval, Hf_e, Hb_e):
        with torch.no_grad():
            ph, _ = model(tgt, init_phase, z_eval, False, PITCH,
                          args.wl, Hf_e)
            slm = torch.complex(torch.cos(ph), torch.sin(ph))
            from propagation_ASM import propagation_ASM
            rec = propagation_ASM(u_in=slm, z=-z_eval, linear_conv=False,
                                  feature_size=[PITCH, PITCH], wavelength=wl,
                                  precomped_H=Hb_e)
            return float(em_psnr_from_amp(torch.abs(rec), tgt))

    def em_psnr_from_amp(rec_amp, target_amp):
        coef = torch.sum(target_amp ** 2) / torch.sum(rec_amp ** 2)
        return psnr_amplitude(rec_amp * torch.sqrt(coef), target_amp)

    def run_eval():
        model.eval()
        v = float(np.mean([recon_empsnr(t, args.z, Hf, Hb)
                           for t in val_imgs.values()]))
        t = float(np.mean([recon_empsnr(t, args.z, Hf, Hb)
                           for t in train_probe.values()]))
        model.train()
        return v, t

    best = -1.0
    history = []
    for ep in range(args.epochs):
        order = np.random.RandomState(args.seed + ep).permutation(800) + 1
        order = order[:args.steps_per_epoch]
        loss_sum = 0.0
        for k, idx in enumerate(order):
            tgt = to_amp(load_train(int(idx)), device)
            optimizer.zero_grad()
            ph, _ = model(tgt, init_phase, args.z, False, PITCH,
                          args.wl, Hf)
            slm = torch.complex(torch.cos(ph), torch.sin(ph))
            from propagation_ASM import propagation_ASM
            rec = propagation_ASM(u_in=slm, z=-args.z, linear_conv=False,
                                  feature_size=[PITCH, PITCH], wavelength=wl,
                                  precomped_H=Hb)
            ra = torch.abs(rec)
            loss = 2.0 * em_mse(ra, tgt) + 1.0 * npcc_loss(ra, tgt)
            loss.backward()
            optimizer.step()
            sched.step()
            loss_sum += float(loss)
            if not np.isfinite(loss_sum):
                print('NaN -- arm VOID (registered divergence gate)')
                break
        v, t = run_eval()
        history.append({'epoch': ep, 'train_loss': loss_sum / len(order),
                        'val_em_psnr': v, 'trainprobe_em_psnr': t})
        print(f'ep{ep}: loss={loss_sum/len(order):.5f} val_emPSNR={v:.2f} '
              f'trainprobe={t:.2f} lr={sched.get_last_lr()[0]:.1e}',
              flush=True)
        if v > best:
            best = v
            torch.save({'epoch': ep, 'model_state_dict': model.state_dict(),
                        'val_em_psnr': v, 'trainprobe_em_psnr': t,
                        'z': args.z, 'wl_nm': args.wl},
                       os.path.join(out_dir, 'best.pth'))

    out = {'card': 'f81', 'arm': 'B', 'z': args.z, 'wl_nm': args.wl,
           'epochs': args.epochs, 'steps_per_epoch': args.steps_per_epoch,
           'best_val_em_psnr': best, 'history': history,
           'anchors': {'p0i_direct_z95': 31.30}}
    with open(os.path.join(out_dir, 'train.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f'best val em-PSNR {best:.3f} @ z={args.z}')


if __name__ == '__main__':
    main()
