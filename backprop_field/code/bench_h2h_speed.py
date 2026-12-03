"""bench_h2h_speed.py -- [82nd card] same-ring speed & params audit:
F-a vs f81_deepband vs SGWN released encoder.

Caliber (pre-registered in docs/05 82nd):
- same GPU (A6000, cuda:0), same python env, same harness input recipe
  (valid 801+i, sqrt amplitude, zero init_phase, lib kernel precomputed)
- timing: cuda-synchronized per-image wall ms, warmup 3, n=10, per z
- timed object: FULL model forward (adapter included: norm + grating sub
  for SGWN; 2x ASM + freq_mult for F-a) -- the fair "one model call" ring
- SGWN extra decomposition: pre-built u, time net(u) only (TPN_R), to
  compare against their official benchmark encoder_forward_ms
- params counted AFTER load; ckpt file bytes recorded
- f81_deepband is the 2nd reference (41st-card precedent: registered,
  not bucketed)
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

import qpaths  # noqa: F401  sys.path bootstrap
import isoz_config as cfg
from net_probe import VALID_PATH  # noqa: F401  single source of truth
from tools import loadimage
from propagation_ASM import propagation_ASM
from eval_isoq_r2 import make_kernel, build_model

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CODE_DIR, os.pardir, 'data')

FA_CKPT = os.path.join(CODE_DIR, os.pardir, 'experiments',
                       'fa_fusion_s42', 'colorcond_best.pth')
F81_CKPT = os.path.join(CODE_DIR, os.pardir, 'experiments',
                        'f81_deepband_s42', 'colorcond_best.pth')
SGWN_CKPT_DIR = '/mnt/sdb/chengxirun/hologram_task/sgwn_repo/checkpoints/sgwn_encoder_dataset_free'

Z_LIST = [100.0, 150.0]
WL_NM = 450.0
N_IMG = 10
WARMUP = 3


def timed_forward(model, amp, init_phase, z, pitch, wl, Hf):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        model(amp, init_phase, z, False, pitch, wl, Hf)
    torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def bench_model(model, name, ks, imgs, device, pitch, wl, extra=None):
    """imgs: list of (amp, init_phase) tensors already on device."""
    out = {'name': name}
    n_par = sum(p.numel() for p in model.parameters())
    out['params'] = int(n_par)
    per_z = {}
    for zi, z in enumerate(Z_LIST):
        Hf, Hb = ks[zi]
        # warmup
        for w in range(WARMUP):
            amp, init_phase = imgs[w]
            with torch.no_grad():
                model(amp, init_phase, z, False, pitch, wl, Hf)
        ms = []
        for i in range(N_IMG):
            amp, init_phase = imgs[i]
            ms.append(timed_forward(model, amp, init_phase, z, pitch, wl, Hf))
        ms_t = torch.tensor(ms)
        per_z['z%d' % int(z)] = {
            'mean_ms': float(ms_t.mean()), 'std_ms': float(ms_t.std()),
            'min_ms': float(ms_t.min()), 'max_ms': float(ms_t.max()),
            'n': N_IMG, 'warmup': WARMUP,
        }
    out['forward_ms'] = per_z
    if extra is not None:
        out['extra'] = extra(model, imgs, ks, device, pitch, wl)
    return out


def sgwn_net_only(adapter, imgs, ks, device, pitch, wl):
    """Decomposition for main-3: pre-build u (backprop field + norm),
    then time adapter.net(u) only -- matches their official
    encoder_forward caliber."""
    per_z = {}
    grating = adapter.grating
    net = adapter.net
    for zi, z in enumerate(Z_LIST):
        Hf, Hb = ks[zi]
        us = []
        for i in range(N_IMG + WARMUP):
            amp, _ = imgs[i]
            amp_c = torch.complex(amp, torch.zeros_like(amp))
            with torch.no_grad():
                u = propagation_ASM(u_in=amp_c, z=z, linear_conv=False,
                                    feature_size=[pitch, pitch],
                                    wavelength=wl, precomped_H=Hf)
                u = u / torch.max(torch.abs(u))
            us.append(u)
        # warmup on net
        for w in range(WARMUP):
            with torch.no_grad():
                net(us[w])
        ms = []
        for i in range(N_IMG):
            u = us[i]
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                net(u)
            torch.cuda.synchronize()
            ms.append((time.time() - t0) * 1000.0)
        ms_t = torch.tensor(ms)
        per_z['z%d' % int(z)] = {
            'mean_ms': float(ms_t.mean()), 'std_ms': float(ms_t.std()),
            'n': N_IMG, 'warmup': WARMUP,
            'note': 'TPN_R only; u pre-built (backprop+norm excluded)',
        }
    del us
    torch.cuda.empty_cache()
    return {'sgwn_net_only_ms': per_z}


def main():
    device = torch.device('cuda:0')
    torch.backends.cudnn.benchmark = True

    n, m, pitch = cfg.N, cfg.M, cfg.PITCH_MM
    wl = WL_NM * 1e-6

    args = SimpleNamespace(n_freqs=16, cond_dim=64, base_res=128)

    print('[82nd] loading models...', flush=True)
    models = []
    # F-a
    a_fa = SimpleNamespace(**vars(args), model_path=FA_CKPT)
    models.append(('fa', build_model('rfield', a_fa, device), FA_CKPT))
    # f81 reference
    a_f81 = SimpleNamespace(**vars(args), model_path=F81_CKPT)
    models.append(('f81_deepband', build_model('rfield', a_f81, device), F81_CKPT))
    # SGWN
    a_sg = SimpleNamespace(**vars(args), model_path=SGWN_CKPT_DIR)
    models.append(('sgwn', build_model('sgwn', a_sg, device), None))

    # kernels (lib, precomputed, excluded from timing)
    kern = make_kernel('lib', n, m, pitch, device)
    ks = [kern(z, WL_NM) for z in Z_LIST]

    # images: verbatim harness recipe
    imgs = []
    for i in range(N_IMG + WARMUP):
        idx = 801 + i
        img = loadimage(VALID_PATH, idx, channel=2, flip=0, m=m, n=n,
                        convert=True, cuda=False)
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        amp = torch.sqrt(img).view(1, 1, n, m).float().to(device)
        imgs.append((amp, torch.zeros(1, 1, n, m, device=device)))

    gpu = torch.cuda.get_device_properties(0)
    rec = {
        'tag': 'bench_h2h_speed',
        'card': '82nd',
        'gpu': {'name': gpu.name, 'total_mb': gpu.total_memory / 1024.0,
                'device': 'cuda:0'},
        'torch': torch.__version__,
        'cudnn_benchmark': True,
        'protocol': {
            'n': n, 'm': m, 'pitch': pitch, 'wl_nm': WL_NM,
            'z_list': Z_LIST, 'n_img': N_IMG, 'warmup': WARMUP,
            'timed': 'cuda-sync per-image wall ms, full model forward '
                     '(adapter/2xASM included), kernel precomp excluded',
            'kernel': 'lib', 'image_ids': '801+i', 'channel': 2,
        },
        'models': [],
    }

    for name, model, ckpt in models:
        print(f'[82nd] benching {name}...', flush=True)
        extra = sgwn_net_only if name == 'sgwn' else None
        entry = bench_model(model, name, ks, imgs, device, pitch, wl,
                            extra=extra)
        if ckpt:
            entry['ckpt_bytes'] = os.path.getsize(ckpt)
        else:
            sd = os.path.join(SGWN_CKPT_DIR, 'model_state_dict.pt')
            entry['ckpt_bytes'] = os.path.getsize(sd)
        rec['models'].append(entry)
        for kz, v in entry['forward_ms'].items():
            print(f"    {name} {kz}: {v['mean_ms']:.1f} "
                  f"+-{v['std_ms']:.2f} ms", flush=True)
        if 'extra' in entry:
            for kz, v in entry['extra']['sgwn_net_only_ms'].items():
                print(f"    {name}[net-only] {kz}: {v['mean_ms']:.1f} ms",
                      flush=True)

    out_path = os.path.join(DATA_DIR, 'bench_h2h_speed.json')
    with open(out_path, 'w') as f:
        json.dump(rec, f, indent=2)
    print(f'[82nd] saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
