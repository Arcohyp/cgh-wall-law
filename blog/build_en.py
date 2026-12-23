#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_en.py — 英文落地页 blog/en/index.html（一页讲完，家规 4：关键数字可溯源）
用法：在 repo 根目录 python blog/build_en.py
数字源：verdict_caliber.json（载波墙/低频墙）、verdict_geo_follow.json（三点缩放、B 判死）、
        verdict_nearfield.json（逐图地板）、verdict_baseline_audit.json（四家同墙 onset）
"""
import json, os
from blog_common import CSS

D = lambda *p: os.path.join(os.path.dirname(os.path.abspath(__file__)), *p)
HERE = os.path.dirname(os.path.abspath(__file__))

def load(*p):
    with open(D(*p), encoding='utf-8') as f:
        return json.load(f)

tw = load('data', 'verdict_caliber.json')['three_walls']
z_wall = tw['carrier_wall_z']                    # ≈110.7
z_low = tw['lowfreq_strategy_wall_z']             # ≈67
geo = load('data', 'verdict_geo_follow.json')
z_p2 = geo['arm_a']['onset_per_seed_mm'][0]       # 55.3
z_p4 = geo['arm_p4']['onset_per_seed_mm'][0]      # 27.1
bs = geo['b_settle']
nf = load('data', 'verdict_nearfield.json')
floor_lo = min(nf['K_scan'][k]['rows'][-1]['z25_mm'] for k in ('803', '810'))
floor_hi = max(nf['K_scan'][k]['rows'][-1]['z25_mm'] for k in ('803', '810'))
aud = load('data', 'verdict_baseline_audit.json')
onsets = sorted({round(v['onset_z']) for k, v in aud['baselines'].items()
                 if k in ('sgwn', 'ccnncgh', 'wgcnet') and 'onset_z' in v})

# 天梯图内联（预览与 Pages 都无路径依赖）
with open(D('assets', 'ladder_fig_en.svg'), encoding='utf-8') as f:
    LADDER_SVG = f.read()

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The wall of neural CGH is a predictable law · cgh-wall-law</title>
<style>%(css)s
.hero .kicker{letter-spacing:.18em;}
ul.tight li{margin:10px 0;line-height:1.75;}
</style>
</head>
<body>
<div class="wrap">
<header class="hero">
<div class="kicker">COMPUTATIONAL HOLOGRAPHY · NEURAL CGH · ENGLISH SUMMARY</div>
<h1>The quality wall of feed-forward neural CGH is a predictable law</h1>
<p class="sub">Every open-source feed-forward hologram network we could audit collapses at the same geometry-determined distance — and the collapse point follows from the optics, not the network.</p>
<div class="meta">Arcohyp · All readings are simulation-caliber · Archived at
<a href="https://doi.org/10.5281/zenodo.25312808">doi.org/10.5281/zenodo.25312808</a> (concept DOI, always latest)</div>
</header>

<h2>The law</h2>
<p>A feed-forward network that maps a target image directly to a phase-only SLM pattern works at long propagation distances and collapses sharply at short ones. Across four open-source networks spanning eight years of architectures (SGWN, CCNN-CGH, WGCNet, HoloNet — plus our own), the collapse onsets coincide at z = %(onsets)s&nbsp;mm (450&nbsp;nm), i.e. one shared value of <b>q&nbsp;=&nbsp;λ·z&nbsp;≈&nbsp;49.8k&nbsp;nm·mm</b>. The position is set by geometry — <b>q\\*&nbsp;=&nbsp;L·p</b> (aperture × pixel pitch) — while the network's learned carrier budget sits just below the grid Nyquist limit (p99 ≈ 0.46–0.49 cyc/px in every network). Retraining on halved pixels moved the wall exactly as predicted, to <b>55.3&nbsp;mm</b> and <b>27.1&nbsp;mm</b> on two independent seeds each (zero spread); doubling the aperture produced no wall at all — <b>geometry sets the scale, learning sets the cliff's hardness</b>.</p>

<figure class="figbox" style="margin:18px 0 6px;">
  %(ladder)s
</figure>
<p>The full picture is a ladder, not a single wall: each encoding strategy has its own demand curve and therefore its own near-field limit — the carrier family at q\\*&nbsp;≈&nbsp;49.8k (a hard cliff), one operator-learning outlier with a soft window at 38.25k, a low-frequency encoding at ≈30k, and per-image optimization reaching a floor of q&nbsp;≈&nbsp;2.8–5.3k (z&nbsp;≈&nbsp;%(floor_lo).0f–%(floor_hi).0f&nbsp;mm, with content-adaptive spectral shaping at a &lt;6%% visual cost).</p>

<h2>The three-part series (in Chinese)</h2>
<ul class="tight">
<li><b>Part 1 · The wall (discovery).</b> Where the collapse is, what it is, and why it cannot be trained away: the wall law q&nbsp;=&nbsp;λ·z with leave-one-out validation, the cross-lineage audit, four mechanism revisions converging on the carrier-frequency ceiling, and the geometry closure (pixels move the wall; aperture does not). <a href="../wall/index.html">阅读篇一 →</a></li>
<li><b>Part 2 · The delivery (engineering).</b> f90, a single-weight feed-forward network that covers z&nbsp;=&nbsp;70–500&nbsp;mm above 25&nbsp;dB by encoding at low carrier demand — including a three-wavelength routing table (boundaries at z\\*&nbsp;≈&nbsp;1.12× the wall), 8-bit-quantization robustness (0.095&nbsp;dB loss), and three rejected shortcuts documented honestly. <a href="../delivery/index.html">阅读篇二 →</a></li>
<li><b>Part 3 · The near field (boundaries).</b> How close is "close": four distinct limits identified — the true carrier wall, the feed-forward low-frequency strategy wall (z&nbsp;≈&nbsp;%(z_low).0f&nbsp;mm), a mask-sampling trap, and the per-image convergence floor — plus a zero-free-parameter spectral-budget model that predicts the 25&nbsp;dB boundary from the target spectrum alone. <a href="../nearfield/index.html">阅读篇三 →</a></li>
</ul>

<h2>Reproducibility</h2>
<p>Every number in the series is traceable to a data file (hover tooltips in the Chinese pages), and the full judgment archive — preregistered criteria, verdict JSONs, and experiment logs — lives in the repository: <a href="https://github.com/Arcohyp/cgh-wall-law">github.com/Arcohyp/cgh-wall-law</a>. Code under MIT; blog text and figures under CC&nbsp;BY&nbsp;4.0. Cite as: Arcohyp. (2026). <i>cgh-wall-law</i> (v0.3.2). Zenodo. <a href="https://doi.org/10.5281/zenodo.25312808">doi.org/10.5281/zenodo.25312808</a>.</p>

<footer>
cgh-wall-law · simulation-caliber · <a href="../index.html">回到中文系列目录</a> · <a href="https://github.com/Arcohyp/cgh-wall-law">GitHub</a>
</footer>
</div>
</body>
</html>""" % {
    'css': CSS,
    'onsets': ' / '.join(map(str, onsets)),
    'floor_lo': floor_lo, 'floor_hi': floor_hi,
    'z_low': z_low,
    'ladder': LADDER_SVG,
}

outdir = os.path.join(HERE, 'en')
os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, 'index.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(PAGE)
print('written %s (%d bytes)' % (out, len(PAGE)))
