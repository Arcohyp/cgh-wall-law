"""[F-a, 75th card] train_fa.py -- fusion candidate: R1 architecture (backprop
field + conditioner) + online random fields + stratified q-sampling + em loss.

Registered design in docs/05 (75th card); component table in docs/07 F1.

  arch     RFieldFreqCondModel VERBATIM (71st card R1, 85,588 params),
           from scratch (no warm start -- DIV2K prior would break the
           dataset-free premise, same registration as R3)
  data     FusionDataset: SGWN random fields + q-stratified (z, wl) sampler
  loss     2.0 * MSE(rec_amp * sqrt(coef), target) + 1.0 * NPCC,
           coef = sum(t^2)/sum(r^2) differentiable (scale freedom removed
           from the network -- SGWN predict's own step)
  budget   20,000 steps batch=1 (SGWN official total_steps anchor),
           LR 2e-4 halved every 4,000 steps (their 20% rule verbatim)
  valid    15 fixed fields x 3 fixed (z, wl): band centre (175, 545),
           edge band (120, 450), out-of-band (250, 520); em-MSE per point,
           best = mean of the three

NaN -> VOID (registered divergence gate). Upstream read-only.

[F-b, 76th card] --arch nocond swaps RFieldFreqCondModel for RFieldNoCondModel
(conditioner ablation, 43,328 params); everything else verbatim. Default
--arch cond reproduces the registered F-a run bit-for-bit.

[79th card, q-extension] --q-min moves the training floor (default 52,250 =
F-a registration; 79th card = 36,000). NaN hardening (78-ter revised
clause, all three registered): (1) grad-norm finite check BEFORE clip and
step -- non-finite grads skip the batch entirely (loss can be finite while
grads are NaN: the killer batch in 78-ter had loss 7.97e-05); (2) npcc
term guarded: Var(target) == 0 exactly -> npcc weight set to 0 for that
batch (bit-constant target fields from generator 1x1 size draws; benign
flats with float32 residue pass through, 78-ter: vb 1e-10~7e-8 all benign);
(3) grad-clip 1.0 kept. Upstream generator NOT touched (read-only, their
L1 loss is immune; mine sits on npcc).
"""
import sys
import os

import qpaths  # noqa: F401  sys.path bootstrap (HOLO / COND / PROBE / QCOND)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from stage1_train import compute_asm_kernels, reconstruct
from train_colorcond import npcc_loss
from fa_dataset import FusionDataset
from rfield_model import RFieldFreqCondModel

VALID_ZWL = [(175.0, 545.0), (120.0, 450.0), (250.0, 520.0)]


def em_mse(recon_amp, target_amp):
    coef = torch.sum(target_amp ** 2) / torch.sum(recon_amp ** 2)
    return nn.functional.mse_loss(recon_amp * torch.sqrt(coef), target_amp), coef


def train(args):
    device = torch.device(f'cuda:{args.device_id}')
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    if args.arch == 'nocond':
        from r2_nofield_model import RFieldNoCondModel
        model = RFieldNoCondModel().to(device)
    else:
        model = RFieldFreqCondModel(n_freqs=args.n_freqs, cond_dim=args.cond_dim,
                                    base_res=args.base_res,
                                    radial_len=args.base_res).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'{args.arch} from-scratch params: {n_params} '
          f'(expect {42260 if args.arch == "nocond" else 85588})')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4000,
                                            gamma=0.5)
    criterion = nn.MSELoss()

    train_ds = FusionDataset(args.num_train, args.n, args.m, seed=42,
                             q_min=args.q_min, q_max=args.q_max,
                             p_band=args.p_band)
    valid_ds = FusionDataset(args.num_valid, args.n, args.m, seed=1042,
                             fixed=True, fixed_zwl=VALID_ZWL)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=1, shuffle=True, num_workers=0, pin_memory=True)
    valid_loader = torch.utils.data.DataLoader(
        valid_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    pitch = args.pitch

    # kernel cache keyed by (z, wl_nm): ~20k distinct pairs is too many to
    # hold (4K complex64 = 66 MB each); rebuild per step instead -- the H
    # construction is one FFT-free analytic eval, cheap vs the 6 FFTs of
    # the forward/backward pass.
    def kernels(z, wl_nm):
        return compute_asm_kernels(args.n, args.m, pitch, wl_nm * 1e-6,
                                   z, device)

    # valid kernels are fixed: precompute once
    valid_kernels = {zwl: kernels(*zwl) for zwl in VALID_ZWL}

    os.makedirs(args.output_dir, exist_ok=True)
    best = float('inf')
    history = {'step': [], 'train_loss': [], 'valid_loss': [],
               'valid_per_point': []}

    def run_valid():
        model.eval()
        per_point = {zwl: [] for zwl in VALID_ZWL}
        with torch.no_grad():
            for target_amp, target_phase, z, wl in valid_loader:
                target_amp = target_amp.to(device)
                target_phase = target_phase.to(device)
                z = float(z[0]) if torch.is_tensor(z) else float(z)
                wl = float(wl[0]) if torch.is_tensor(wl) else float(wl)
                Hf, Hb = valid_kernels[(z, wl)]
                recon_amp = reconstruct(model, target_amp, target_phase,
                                        z, pitch, wl * 1e-6, Hf, Hb)
                v, _ = em_mse(recon_amp, target_amp)
                per_point[(z, wl)].append(v.item())
        means = {k: float(np.mean(v)) for k, v in per_point.items()}
        return float(np.mean(list(means.values()))), means

    v0, vp0 = run_valid()
    print(f'init valid em-MSE mean={v0:.6f} per-point={vp0}')

    step = 0
    epoch = 0
    done = False
    skip_count = 0  # [79th] batches skipped by the grad-norm finite guard
    while not done:
        train_ds.set_epoch(epoch)
        model.train()
        loss_sum, nb = 0.0, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} (step {step})',
                    leave=False)
        for target_amp, target_phase, z, wl in pbar:
            target_amp = target_amp.to(device)
            target_phase = target_phase.to(device)
            z = float(z[0]) if torch.is_tensor(z) else float(z)
            wl = float(wl[0]) if torch.is_tensor(wl) else float(wl)
            Hf, Hb = kernels(z, wl)
            optimizer.zero_grad()
            recon_amp = reconstruct(model, target_amp, target_phase,
                                    z, pitch, wl * 1e-6, Hf, Hb)
            mse, _ = em_mse(recon_amp, target_amp)
            # [79th, hardening (2)] npcc guard: bit-constant target field
            # (Var(target)==0 exactly) -> npcc term EXCLUDED from the loss
            # graph, not zero-weighted. Zero-weighting does NOT work: the
            # NaN is born inside npcc's sqrt backward (0/0 with vb=0), and
            # a zero incoming gradient still hits 0*inf=NaN at that node.
            # Excluding the term skips backward through npcc entirely.
            # 78-ter: killer vb=0.0 gave grad_npcc=NaN with FINITE loss
            # (7.97e-05); benign flats (vb 1e-10~7e-8) keep full loss.
            tgt_centered = target_amp - target_amp.mean()
            vb = torch.sum(tgt_centered ** 2)
            if (vb == 0).item():
                loss = args.mse_weight * mse
            else:
                loss = args.mse_weight * mse \
                    + args.npcc_weight * npcc_loss(recon_amp, target_amp)
            loss.backward()
            # [79th, hardening (1)] grad-norm finite check BEFORE clip/step:
            # non-finite grads skip the batch (no optimizer.step, no
            # sched.step -- zero_grad next loop clears them). 78-ter showed
            # loss-side guards are insufficient.
            gn = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float('inf'))  # norm without clipping
            if not torch.isfinite(gn):
                optimizer.zero_grad()
                skip_count += 1
                if math.isfinite(loss.item()):
                    loss_sum += loss.item()
                nb += 1; step += 1
                if step % 200 == 0:
                    pbar.set_postfix(loss=f'{loss_sum / nb:.5f}',
                                     lr=f'{sched.get_last_lr()[0]:.1e}',
                                     skip=f'{skip_count}')
                if step >= args.total_steps:
                    print('skip at total_steps boundary -- exiting loop',
                          flush=True)
                    done = True
                    break
                continue
            if args.grad_clip > 0:  # [78-bis] 0.0 = off = bitwise F-a/F-b path
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               args.grad_clip)
            optimizer.step()
            sched.step()
            loss_sum += loss.item(); nb += 1; step += 1
            if step % 200 == 0:
                pbar.set_postfix(loss=f'{loss_sum / nb:.5f}',
                                 lr=f'{sched.get_last_lr()[0]:.1e}')
            if step >= args.total_steps:
                done = True
                break
        avg_train = loss_sum / max(nb, 1)
        avg_valid, per_point = run_valid()
        print(f'step {step}: train={avg_train:.6f} valid(em-MSE)={avg_valid:.6f} '
              f'per-point={ {f"z{k[0]:.0f}/w{k[1]:.0f}": round(v, 5) for k, v in per_point.items()} }',
              flush=True)
        history['step'].append(step)
        history['train_loss'].append(avg_train)
        history['valid_loss'].append(avg_valid)
        history['valid_per_point'].append(
            {f'z{k[0]:.0f}_w{k[1]:.0f}': v for k, v in per_point.items()})

        if not np.isfinite(avg_train) or not np.isfinite(avg_valid):
            print('NaN/inf in loss -- arm VOID (registered divergence gate)')
            break

        if avg_valid < best:
            best = avg_valid
            torch.save({'step': step, 'model_state_dict': model.state_dict(),
                        'train_loss': avg_train, 'valid_loss': avg_valid,
                        'valid_per_point': per_point},
                       os.path.join(args.output_dir, 'colorcond_best.pth'))
            print('  -> new best saved')

        epoch += 1  # [78th card] fix: without this every pass reseeds the
                    # same RNG stream (1000 fixed samples cycled, not 20k fresh)

    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f'done. best valid em-MSE={best:.6f} at step '
          f'{history["step"][int(np.argmin(history["valid_loss"]))]} '
          f'| grad-guard skipped {skip_count} batches')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', choices=['cond', 'nocond'], default='cond',
                   help='cond = F-a (RFieldFreqCondModel); nocond = F-b ablation '
                        '(RFieldNoCondModel, conditioner removed)')
    p.add_argument('--output-dir', default='./experiments/fa_fusion_s42')
    p.add_argument('--total-steps', type=int, default=20000)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--num-train', type=int, default=1000,
                   help='steps per epoch (fresh fields each epoch)')
    p.add_argument('--num-valid', type=int, default=15)
    p.add_argument('--device-id', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n', type=int, default=2160)
    p.add_argument('--m', type=int, default=3840)
    p.add_argument('--pitch', type=float, default=0.0036)
    p.add_argument('--n-freqs', type=int, default=16)
    p.add_argument('--cond-dim', type=int, default=64)
    p.add_argument('--base-res', type=int, default=128)
    p.add_argument('--mse-weight', type=float, default=2.0)
    p.add_argument('--npcc-weight', type=float, default=1.0)
    p.add_argument('--grad-clip', type=float, default=0.0,
                   help='max grad norm; 0 = off (bitwise F-a/F-b behavior)')
    p.add_argument('--q-min', type=float, default=52250.0,
                   help='[79th] training-floor q (F-a registration 52,250; '
                        'q-extension card value 36,000)')
    p.add_argument('--q-max', type=float, default=135000.0,
                   help='[81st] training-ceiling q (registered 135,000; '
                        'narrow-band card value 54,000)')
    p.add_argument('--p-band', type=float, default=0.3,
                   help='[81st] in-band oversampling prob (registered 0.3; '
                        'set 0 when the card q-range misses BAND)')
    args = p.parse_args()
    train(args)


if __name__ == '__main__':
    main()
