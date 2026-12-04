"""sgwn_f84_eval.py -- [84th card, D step] evaluate the FINE-TUNED
SGWN-Encoder (from sgwn_finetune.py) under the three pre-registered
criteria of docs/05 84th:

  mainA  honest em caliber, z = 80..120 @450 nm, 1 mm grid, 41 points.
         Reading pipeline VERBATIM from eval_fa_finez.py --arch sgwn
         (the G4/83rd line): loadimage-cropped 60 imgs idx 801-860,
         lib kernels, sqrt amplitude, zero init_phase, dual readout;
         em (energy-matched) is the primary.
         -> em-onset (first z with em >= 25) must move BELOW 111
            (baseline 111) for the prescription to work cross-framework.

  mainB  their native caliber on the SAME weights & grid: their Optics
         (Matsushima moving mask), their image handling (cv2 BGR ch0 +
         resize, 10 imgs), uint8 intensity PSNR with per-image intensity
         coefficient -- sgwn_em_finez.py pipeline verbatim, model swapped.
         -> z <= 110 int readings reaching >= 20 dB = revived.

  mainC  in-band guard: z = 145..205 @450 (BAND_Z of the 74th verdict)
         on the em pipeline; drop < 3 dB vs baseline = no forgetting.
         Baseline anchors read from isoq_sgwn_h2h_lib.json on the fly.

Model loading: the finetune script saves the inner TPN_R state_dict
(ft_epochN.pt, THEIR save convention) -- wrapped back with Hardtanh here,
same as checkpoint_utils.load_phase_model does.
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

BP = '/mnt/sda/<USER>/hologram_task/expanded_work/backprop_field_encoding'
CODE = os.path.join(BP, 'code')
SGWN_REPO = '/mnt/sdb/<USER>/hologram_task/sgwn_repo'
sys.path.insert(0, CODE)
sys.path.insert(0, SGWN_REPO)

import qpaths  # noqa: F401  sys.path bootstrap
import hyperparams  # noqa: E402
from net_probe import psnr_amplitude, VALID_PATH  # single source of truth
from tools import loadimage  # noqa: E402
from propagation_ASM import propagation_ASM  # noqa: E402
from CNNs import TPN_R  # noqa: E402
from Optics import Optics  # noqa: E402

N, M = 2160, 3840
CHANNEL = 0  # their BGR channel 0 = 450 nm
WL_NM = 450
ZS_MM = list(range(80, 121))
ZS_INBAND_MM = [145.0, 155.0, 165.0, 175.0, 185.0, 195.0, 205.0]


def load_ft_model(ck_path, device):
    sys.path.insert(0, SGWN_REPO)
    import torch.nn as nn
    net = TPN_R()
    sd = torch.load(ck_path, map_location=device, weights_only=True)
    if any(k.startswith('0.') for k in sd):  # container-saved prefix, strip
        sd = {k[2:]: v for k, v in sd.items()}
    net.load_state_dict(sd)
    net = net.to(device).eval()  # BN running stats, matching load_phase_model
    return torch.nn.Sequential(net, nn.Hardtanh(-torch.pi, torch.pi))


def em_scan(model, device, zs_mm, n_img=60):
    """G4/83rd line VERBATIM: loadimage crop 60 imgs, lib kernels,
    dual readout, em primary."""
    device_ = device
    pitch = 3.6e-3  # mm (their pitch 3.6um, our cfg.PITCH_MM)
    wl = WL_NM * 1e-6  # m
    init_phase = torch.zeros(1, 1, N, M, device=device_)
    rows = []
    imgs = []
    for img_i in range(n_img):
        idx = 801 + img_i
        img = loadimage(VALID_PATH, idx, channel=2, flip=0, m=M, n=N,
                        convert=True, cuda=False)
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        imgs.append(torch.sqrt(img).view(1, 1, N, M).float().to(device_))
    for z in zs_mm:
        Hf = propagation_ASM(torch.empty(1, 1, N, M), feature_size=[pitch, pitch],
                             wavelength=wl, z=float(z), linear_conv=False,
                             return_H=True).to(device_)
        Hb = propagation_ASM(torch.empty(1, 1, N, M), feature_size=[pitch, pitch],
                             wavelength=wl, z=-float(z), linear_conv=False,
                             return_H=True).to(device_)
        ps_em, ps_pl = [], []
        for amp in imgs:
            with torch.no_grad():
                amp_c = torch.complex(amp, torch.zeros_like(amp))
                u = propagation_ASM(u_in=amp_c, z=float(z), linear_conv=False,
                                    feature_size=[pitch, pitch], wavelength=wl,
                                    precomped_H=Hb)
                u = u / torch.max(torch.abs(u))
                phs = model(u)
                phs = phs - grating
                slm = torch.complex(torch.cos(phs), torch.sin(phs))
                rc = propagation_ASM(u_in=slm, z=-float(z), linear_conv=False,
                                     feature_size=[pitch, pitch], wavelength=wl,
                                     precomped_H=Hf)
            rec_amp = torch.abs(rc)
            ps_pl.append(psnr_amplitude(rec_amp, amp))
            coef = torch.sum(amp ** 2) / torch.sum(rec_amp ** 2)
            ps_em.append(psnr_amplitude(rec_amp * torch.sqrt(coef), amp))
        rows.append({'z': float(z), 'wl_nm': WL_NM, 'q': float(z) * WL_NM,
                     'psnr_mean': round(float(np.mean(ps_pl)), 3),
                     'psnr_std': round(float(np.std(ps_pl)), 3),
                     'psnr_em_mean': round(float(np.mean(ps_em)), 3),
                     'psnr_em_std': round(float(np.std(ps_em)), 3)})
        print(f'[em] z={z:6.1f}  em {rows[-1]["psnr_em_mean"]:6.2f}  '
              f'plain {rows[-1]["psnr_mean"]:6.2f}', flush=True)
        del Hf, Hb
        torch.cuda.empty_cache()
    return rows


def native_scan(model, device, zs_mm, n_img=10):
    """Their pipeline VERBATIM (sgwn_em_finez.py): their Optics, their image
    handling, uint8 intensity PSNR + per-image intensity coefficient."""
    hyperparams.Hyperparams.device = device
    one = torch.tensor(1.0 + 0j, device=device)
    imgs = []
    for i in range(n_img):
        path = os.path.join(VALID_PATH, f'{801 + i:04d}.png')
        img = cv2.imread(path)[:, :, CHANNEL]
        if img.shape[0] != N or img.shape[1] != M:
            img = cv2.resize(img, (M, N))
        imgs.append((img, torch.from_numpy(np.sqrt(img.astype(np.float32) / 255))
                     .view(1, 1, N, M).to(device)))
    rows = []
    for z in zs_mm:
        op = Optics(channel=CHANNEL, first_z=z * 1e-3, delta_z=0.005,
                    layer_num=1)
        ps_em, ps_int = [], []
        for img, amp in imgs:
            with torch.no_grad():
                u = torch.polar(amp, torch.zeros_like(amp))
                u = op.prop_asm(op.h_backward_s, one, u0=u)
                u = u / torch.max(torch.abs(u))
                phs = model(u)
                phs = phs - op.phase_grating
                rec_u = op.prop_asm(op.h_forward_s, one, phs_in=phs)
            rec_amp = torch.abs(rec_u)
            coef = torch.sum(amp ** 2) / torch.sum(rec_amp ** 2)
            ps_em.append(psnr_amplitude(rec_amp * torch.sqrt(coef), amp))
            rec_ints = rec_amp ** 2
            rec_u8 = (rec_ints * coef * 255).round().squeeze().cpu().numpy()
            rec_u8 = rec_u8.clip(0, 255).astype(np.uint8)
            ps_int.append(float(sk_psnr(img, rec_u8, data_range=255)))
        rows.append({'z': float(z), 'wl_nm': WL_NM,
                     'psnr_em_mean': round(float(np.mean(ps_em)), 3),
                     'psnr_em_std': round(float(np.std(ps_em)), 3),
                     'psnr_int_mean': round(float(np.mean(ps_int)), 3),
                     'psnr_int_std': round(float(np.std(ps_int)), 3)})
        print(f'[native] z={z:6.1f}  int {rows[-1]["psnr_int_mean"]:6.2f}  '
              f'em {rows[-1]["psnr_em_mean"]:6.2f}', flush=True)
        del op
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='ft_epochN.pt from sgwn_finetune.py')
    ap.add_argument('--device-id', type=int, default=0)
    ap.add_argument('--stage', default='full', choices=['full', 'em', 'native', 'inband'])
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.device_id}')

    model = load_ft_model(args.ckpt, device)

    # grating for em pipeline: one throwaway Optics (resolution-only)
    global grating
    hyperparams.Hyperparams.device = device
    op0 = Optics(channel=CHANNEL, first_z=0.005, delta_z=0.005, layer_num=1)
    grating = op0.phase_grating.float()
    del op0
    torch.cuda.empty_cache()

    out = {'card': '84th eval', 'ckpt': args.ckpt,
           'model_src': 'sgwn_finetune.py output (their framework, z 80-120mm)'}
    t0 = time.time()

    if args.stage in ('full', 'em'):
        out['em_rows'] = em_scan(model, device, ZS_MM)
        ems = [r['psnr_em_mean'] for r in out['em_rows']]
        zs = [r['z'] for r in out['em_rows']]
        onset = next((z for z, v in zip(zs, ems) if v >= 25.0), None)
        out['em_onset_z'] = onset
        out['em_deep_mean'] = round(float(np.mean([v for z, v in zip(zs, ems)
                                                   if z <= 110])), 3)
        print(f'[mainA] em onset z = {onset}  deep(z<=110) mean = {out["em_deep_mean"]}')

    if args.stage in ('full', 'native'):
        out['native_rows'] = native_scan(model, device, ZS_MM)
        ints = [r['psnr_int_mean'] for r in out['native_rows']]
        zs = [r['z'] for r in out['native_rows']]
        out['native_deep_max'] = round(float(max(v for z, v in zip(zs, ints)
                                                 if z <= 110)), 3)
        print(f'[mainB] native deep (z<=110) max int = {out["native_deep_max"]}')

    if args.stage in ('full', 'inband'):
        out['inband_rows'] = em_scan(model, device, ZS_INBAND_MM)
        out['inband_em_mean'] = round(float(np.mean(
            [r['psnr_em_mean'] for r in out['inband_rows']])), 3)
        print(f'[mainC] in-band em mean = {out["inband_em_mean"]}')

    out['elapsed_s'] = round(time.time() - t0, 1)
    suffix = os.path.basename(args.ckpt).replace('.pt', '')
    opath = os.path.join(qpaths.DATA, f'sgwn_finetuned_eval_{suffix}.json')
    with open(opath, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'written {opath}')


if __name__ == '__main__':
    main()
