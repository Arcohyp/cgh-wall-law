"""fa_dataset.py -- [75th card, arm F-a] online random complex fields with
stratified (z, lambda) sampling.

Field recipe: generate_field from r3_randomfield_dataset (SGWN
DF_D_R_90_90_L_350_350 ported verbatim) -- reused, not reimplemented.
The (z, lambda) sampler is the 75th-card registered design:

  q ~ Uniform[Q_MIN, Q_MAX]              (the wall axis, paved end to end)
  wl ~ Uniform[440, 650] nm              z = q / wl
  with probability P_BAND: (z, wl) ~ Uniform[145,205] x Uniform[440,650]
                                         (in-band oversampling, T1 protection)

Q_MIN = 52,250 (operator floor  49,766 x 1.05, registered: the training
distribution does not touch the sub-floor zone -- the operator gives nothing
there). Q_MAX = 135,000 (delivery-range upper envelope 205 x 650 = 133,250).

[79th card, q-extension] q_min is now an __init__ kwarg (default 52,250 =
bitwise F-a/F-b registration; the q-extension card passes 36,000 = P0h
padded-operator scan floor, below the zero-training decodable boundary
q*~49.8k). The 1x1 generator tail (bit-constant fields) is deliberately NOT
fixed here: upstream read-only, and 78-ter judged their L1 loss immune;
our npcc guard in the trainer handles the fuse (78-ter revised clause 2).

__getitem__ returns (target_amp, target_phase, z_mm, wl_nm); the phase feeds
the model's backprop input as init_phase (dataset-free mode, same as R3).
Determinism: num_workers=0; train RNG reseeded per epoch via set_epoch;
valid split materialized once with fixed (z, wl) points.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from r3_randomfield_dataset import generate_field

Q_MIN = 52250.0
Q_MAX = 135000.0
P_BAND = 0.3
BAND_Z = (145.0, 205.0)
BAND_WL = (440.0, 650.0)


class FusionDataset(Dataset):
    def __init__(self, num_samples, n, m, seed, fixed=False,
                 fixed_zwl=None, q_min=Q_MIN, q_max=Q_MAX, p_band=P_BAND):
        self.num_samples = num_samples
        self.n, self.m = n, m
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self.fixed = None
        self.fixed_zwl = fixed_zwl  # list of (z, wl) cycled over valid items
        self.q_min = q_min  # [79th] training floor; default = F-a reg.
        self.q_max = q_max  # [81st] ceiling; default = registered 135,000
        self.p_band = p_band  # [81st] in-band oversampling prob; 0 for
        # narrow-q cards whose range doesn't intersect BAND (keeps the
        # registered 0.3 default for all earlier calibers)
        if fixed:
            self.fixed = [generate_field(self.rng, n, m)
                          for _ in range(num_samples)]

    def __len__(self):
        return self.num_samples

    def _sample_zwl(self, rng):
        if rng.random() < self.p_band:
            z = rng.uniform(*BAND_Z)
            wl = rng.uniform(*BAND_WL)
        else:
            q = rng.uniform(self.q_min, self.q_max)
            wl = rng.uniform(*BAND_WL)
            z = q / wl
        return float(z), float(wl)

    def __getitem__(self, idx):
        if self.fixed is not None:
            amp, ph = self.fixed[idx]
        else:
            amp, ph = generate_field(self.rng, self.n, self.m)
        if self.fixed_zwl is not None:
            z, wl = self.fixed_zwl[idx % len(self.fixed_zwl)]
        else:
            z, wl = self._sample_zwl(self.rng)
        return (torch.from_numpy(amp).unsqueeze(0),
                torch.from_numpy(ph).unsqueeze(0), z, wl)

    def set_epoch(self, epoch):
        # reseed train RNG per epoch: fresh fields, deterministic given seed
        self.rng = np.random.RandomState(self.seed + 1000 * epoch)
