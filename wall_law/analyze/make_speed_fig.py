"""组会 16 号问题 5 页配图 fig_speed_packed.png（零 GPU，全部现读 JSON）。

一条信息：同一个交付（2 权重 + K20 精修，4K 图），三个跑法的时间对照——
GPU 原生 274 ms / GPU packed3x 167 ms / CPU packed3x ~X s。
数据现读（家规 4）：data/speed_anchor_probe.json（GPU 原生）、
data/speed_anchor_probe_packed.json（GPU packed）、
data/cpu_speed_probe_packed.json（CPU packed）。渲染后程序化体检
（PNG 宽 ≤2000、英文标签、无内部代号）。
用法：/home/<USER>/.conda/envs/env/bin/python analyze/make_speed_fig.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, os.path.join(ROOT, 'paper'))

import figstyle  # noqa: E402

figstyle.apply()
PAL = figstyle.PAL

OUT = os.path.join(HERE, '..', 'figures', 'fig_speed_packed.png')


def main():
    nat = json.load(open(os.path.join(ROOT, 'data', 'speed_anchor_probe.json')))
    pk = json.load(open(os.path.join(ROOT, 'data',
                                     'speed_anchor_probe_packed.json')))
    cpu = json.load(open(os.path.join(ROOT, 'data',
                                      'cpu_speed_probe_packed.json')))

    gpu_native = nat['per_z']['z100']['deployment_ms'][
        '2w_forward_plus_adamK20']['mean_ms']
    gpu_packed = pk['per_z']['z100']['deployment_ms'][
        '2w_forward_plus_adamK20']['mean_ms']
    cpu_packed = cpu['per_image_s']['packed_2w_K20'] * 1e3

    labels = ['GPU\n(native)', 'GPU\n(packed3x)', 'CPU\n(packed3x)']
    vals = [gpu_native, gpu_packed, cpu_packed]
    colors = [PAL['grey'], PAL['blue'], PAL['orange']]

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.annotate(f'{v:,.0f} ms' if v < 2000 else f'{v/1e3:.1f} s',
                    (b.get_x() + b.get_width() / 2, v),
                    ha='center', va='bottom', fontsize=17,
                    fontweight='bold')
    ax.set_ylabel('ms per 4K hologram (2 weights + 20-step refine)',
                  fontsize=14)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=12)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=110)
    w, h = figsize = __import__('PIL.Image', fromlist=['open']).open(OUT).size
    assert w <= 2000, w
    print('saved', os.path.abspath(OUT), f'{w}x{h}',
          '| ms:', [round(v, 1) for v in vals])


if __name__ == '__main__':
    main()
