"""sgwn_finetune.py -- [84th card, C step] fine-tune the RELEASED
SGWN-Encoder dataset_free checkpoint INSIDE THEIR OWN TRAINING FRAMEWORK
with the z-window moved from their training origin (5 mm) to our deep
narrow band (z = 80..120 mm, the f81 window), everything else verbatim.

What is THEIRS (verbatim from Trainer.train_dataset_free + train_dataset_free.py):
  - the training loop:  u = random field / max|u|  ->  TPN_R + Hardtanh
    -> phs - phase_grating  ->  their Optics prop_asm forward
    ->  L1(coef * |rec|, |target|),  coef = sum|target| / sum|rec| clamp[0.7, 1.5]
  - the dataset-free random field generator (HolographyDataset, DF_D_R_90_90_L_350_350)
  - the optimizer family: Adam + StepLR, batch 1, 400 samples/epoch (their original)
  - structural propagation in training (h_g = 1), as their released config

What is OURS (the ONLY change, pre-registered docs/05 84th):
  - first_z: 0.005 -> sampled from the deep narrow band z ~ U[80, 120] mm
    (per-batch random draw INSIDE the window, matching our f81 window;
    the Optics transfer function and its Matsushima band-limit mask are
    re-precalculated for each drawn z, exactly as their z-list evaluation
    scripts do -- so the mask moves with z, their convention preserved)

Budget (pre-registered): <= 20 epochs x 400 samples, GPU 0.
Output: backprop_field_encoding/data/sgwn_finetune_train_log.json
        checkpoints saved to experiments/sgwn_finetune_84th/
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

SGWN_REPO = '/mnt/sdb/<USER>/hologram_task/sgwn_repo'
sys.path.insert(0, SGWN_REPO)

import hyperparams  # noqa: E402  (theirs, sets Hyperparams.device)
from CNNs import TPN_R  # noqa: E402  (theirs)
from Optics import Optics  # noqa: E402  (theirs)
from HolographyDataset import HolographyDataset  # noqa: E402  (theirs)
from checkpoint_utils import load_phase_model  # noqa: E402  (theirs)

BP = '/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding'
OUT_DIR = os.path.join(BP, 'experiments', 'sgwn_finetune_84th')
CKPT_DIR = os.path.join(SGWN_REPO, 'checkpoints', 'sgwn_encoder_dataset_free')

# [84th] the ONLY deltas vs their released config:
CHANNEL = 0          # 450 nm branch (matches G4/83rd evaluation line)
Z_LO, Z_HI = 0.080, 0.120   # deep narrow band, f81 window, meters
EPOCHS = 20
TRAIN_IMAGE_NUM = 400       # their original per-epoch sample count
BATCH_SIZE = 1              # theirs
LR = 5e-4 * BATCH_SIZE * 2  # theirs (train_dataset_free.py: 5e-4 * batch * 2)
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.device_id}')
    hyperparams.Hyperparams.device = device

    os.makedirs(OUT_DIR, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # --- their model, their loader ---
    hyperparams.Hyperparams.train_image_num = TRAIN_IMAGE_NUM
    hyperparams.Hyperparams.batch_size = BATCH_SIZE
    hyperparams.Hyperparams.epochs = args.epochs
    hyperparams.Hyperparams.learning_rate = LR
    hyperparams.Hyperparams.total_steps = args.epochs * (TRAIN_IMAGE_NUM // BATCH_SIZE)
    hyperparams.Hyperparams.learning_rate_step_size = max(1, int(hyperparams.Hyperparams.total_steps * 0.2))
    hyperparams.Hyperparams.learning_rate_gamma = 0.5  # their default in hyperparams.py

    model = load_phase_model(CKPT_DIR, device=device)   # released weights
    phs_net = nn.Sequential(model.to(device),
                            nn.Hardtanh(-torch.pi, torch.pi))  # their Trainer wrap

    optimizer = torch.optim.Adam(phs_net.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, hyperparams.Hyperparams.learning_rate_step_size,
        hyperparams.Hyperparams.learning_rate_gamma)
    l1 = nn.L1Loss().to(device)

    # dataset-free generator, theirs verbatim (channel only sets wavelength)
    dataset = HolographyDataset('DF_D_R_90_90_L_350_350',
                                Optics(channel=CHANNEL, first_z=Z_LO,
                                       delta_z=0.005, layer_num=1,
                                       LCoS_res_h=1080, LCoS_res_w=1920))

    rng = np.random.RandomState(SEED)
    log = {'card': '84th', 'stage': 'finetune',
           'model_src': CKPT_DIR, 'channel': CHANNEL, 'wl_nm': 450,
           'z_window_m': [Z_LO, Z_HI], 'epochs': args.epochs,
           'train_image_num': TRAIN_IMAGE_NUM, 'batch_size': BATCH_SIZE,
           'lr': LR, 'seed': SEED,
           'epoch_losses': [], 'epoch_coef': [],
           'z_draws': [], 'saved': []}

    t0 = time.time()
    one = torch.tensor(1.0 + 0j, device=device)
    for epoch in range(args.epochs):
        phs_net.train()
        losses, coefs = [], []
        for i in range(TRAIN_IMAGE_NUM):
            real_slm, imag_slm, _ = dataset[i]
            u_data = torch.complex(real_slm, imag_slm).to(device)
            if u_data.dim() == 3:
                u_data = u_data.unsqueeze(0)

            z = float(rng.uniform(Z_LO, Z_HI))  # [84th] the ONLY change
            op = Optics(channel=CHANNEL, first_z=z, delta_z=0.005,
                        layer_num=1, LCoS_res_h=1080, LCoS_res_w=1920)
            log['z_draws'].append(round(z, 4))

            u = u_data / torch.max(torch.abs(u_data))
            optimizer.zero_grad()
            phs_slm = phs_net(u)
            phs_slm = phs_slm - op.phase_grating

            with torch.no_grad():
                rec_u_abs = torch.abs(op.prop_asm(op.h_forward_s, op.h_forward_g, u0=u_data))

            # structural propagation: h_g = 1 (their released config)
            h_g = one
            rec_holo_abs = torch.abs(op.prop_asm(op.h_forward_s, h_g, phs_in=phs_slm))

            coef = torch.clamp(torch.sum(rec_u_abs) / torch.sum(rec_holo_abs), 0.7, 1.5)
            loss = l1(coef * rec_holo_abs, rec_u_abs)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            coefs.append(float(coef))
            del op
            if (i + 1) % 100 == 0:
                torch.cuda.empty_cache()

        scheduler.step()
        em = float(np.mean(losses))
        log['epoch_losses'].append(round(em, 6))
        log['epoch_coef'].append(round(float(np.mean(coefs)), 4))
        print(f'[84th ft] epoch {epoch + 1}/{args.epochs}  loss {em:.5f}  '
              f'coef {np.mean(coefs):.3f}  ({time.time() - t0:.0f}s)', flush=True)

        # save per-epoch so evaluation can start on any epoch budget
        ck = os.path.join(OUT_DIR, f'ft_epoch{epoch + 1}.pt')
        torch.save(model.state_dict(), ck)  # inner TPN_R, no Hardtanh (their save convention)
        log['saved'].append(ck)

    log['elapsed_s'] = round(time.time() - t0, 1)
    out = os.path.join(BP, 'data', 'sgwn_finetune_train_log.json')
    with open(out, 'w') as f:
        json.dump(log, f, indent=1)
    print(f'written {out}')


if __name__ == '__main__':
    main()
