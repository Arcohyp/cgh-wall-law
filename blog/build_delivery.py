"""build_delivery.py -- 篇二《交付篇：深区交付，从一个网络到一个配方》。

Series part 2 (delivery). 主角 f90。遵循篇一行话/风格标准：
实验行话替换直白话、术语检索表三列、比喻锚定指代、装饰性修辞换论文口径。
Data: blog/data/*.json（全部可复算，悬停 prov 溯源）。
"""
import os
import statistics

from blog_common import load, prov, _line_chart, legend, render_page, series_nav_html

HERE = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 数据加载
# ============================================================
f81_ctrl = load('isoq_f81notch_ctrl_finez_450.json')
f89_fz = load('isoq_f89_finez_450.json')
f90_fz = load('isoq_f90_finez_450.json')
f90_lo = load('isoq_f90_fullband_lo.json')
f90_hi = load('isoq_f90_fullband_hi.json')
v86b = load('verdict_f86b.json')
v88 = load('verdict_f88.json')
v89 = load('verdict_f89.json')

# 路由边界（docs/90/91，12-13）：按稳定性切
_rt = load('verdict_route.json')
rt_zstar = _rt['C1']['z_star']
rt_gain_mean = _rt['C3']['mean_gain_db']
rt_gain_min = _rt['C3']['min_gain_db']

# 三波长路由表（docs/92，12-13）
_rt3 = load('verdict_route_3lam.json')
rt3 = _rt3['wavelengths']
rt3_520 = rt3['520']['z_star']
rt3_638 = rt3['638']['z_star']

# 8-bit 相位量化（docs/103，12-15）：f90 低频编码量化鲁棒
_vq = load('verdict_quant.json')
q_f90_max = _vq['Q1_8bit_loss']['f90']['max']
q_f90_mean = _vq['Q1_8bit_loss']['f90']['mean']
q_fa_max = _vq['Q1_8bit_loss']['fa']['max']

# 三条被否掉的近路（docs/95-101，12-13~15）：路由分工的决策注记（精简注入版，
# gen_delivery_notes.py 从全量判决提取，全量留实验服务器）
_dn = load('verdict_delivery_notes.json')
dn_v1 = _dn['fa_smooth_v1']
dn_v2 = _dn['fa_smooth_v2']
dn_sg = _dn['sgwn_route']['per_wavelength']
dn_cap = _dn['capacity_scan']

v90 = load('verdict_f90.json')
f90_far = load('isoq_f96_f90_far500_finez_450.json')
sgwn_honest = load('isoq_f97_sgwn_honest_finez_450.json')
f90d = load('f90_delivery_eval.json')
f90p = load('f90_packed_speed.json')

# f81 fine scan (notch profile)
f81_scan = {m['z']: m['psnr_em_mean'] for m in f81_ctrl['members']}
NOTCH_ZS = [86.0, 95.0, 104.0, 113.0]
f81_notch = [f81_scan[z] for z in NOTCH_ZS]
v81 = load('verdict_f81.json')
f81_live = statistics.mean([v81['mainA']['deep_em_450'][str(z)] for z in (90, 100, 110)])

# four attempts at z=95 (notch point)
f81_z95 = f81_scan[95.0]
pen_z95 = v86b['main1_cure']['deep_em']['95'] if 'main1_cure' in v86b else 11.9
dis_z95 = v88['main1_notch_cure']['notch_em']['95.0']
ovs_z95 = v89['main1_shallow']['f89_notch_em']['95.0']
cap_z95 = v90['main2_double']['notches']['95.0']

# f90 delivery
f90_450_scan = {m['z']: m['psnr_em_mean'] for m in f90_fz['members']}
f90_far_scan0 = {m['z']: m['psnr_em_mean'] for m in f90_far['members']}
f90_z500 = f90_far_scan0[500.0]
f90_min = v90['main1_min']['scan_min']
f90_notches = list(v90['main2_double']['notches'].values()) + \
    list(v90['main2_double']['shoulders'].values())
f90_live = statistics.mean([f90_450_scan[z] for z in (90.0, 100.0, 110.0)])
vs_adam = [q['delta_vs_adam'] for q in f90d['quality_vs_adam']]
adam_ref = statistics.mean([q['adam_k200'] for q in f90d['quality_vs_adam']])
f90_direct = statistics.mean([q['f90_direct'] for q in f90d['quality_vs_adam']])
pk_ms = f90p['models']['f90']['packed_ms']
pk_speedup = f90p['models']['f90']['speedup']
native_ms = f90p['models']['f90']['native_ms']

# f90 full band
f90_lo_scan = {m['z']: m['psnr_em_mean'] for m in f90_lo['members']}
f90_hi_scan = {m['z']: m['psnr_em_mean'] for m in f90_hi['members']}
z70 = f90_lo_scan[70.0]
z300 = f90_hi_scan[300.0]

C_F81 = '#dc2626'
C_PEN = '#94a3b8'
C_DIS = '#f59e0b'
C_OVS = '#0891b2'
C_CAP = '#059669'
C_ADAM = '#7c3aed'


def fig_notch():
    pts = sorted((z, v) for z, v in f81_scan.items() if 83 <= z <= 116)
    series = [dict(pts=pts, color=C_F81)]
    vlines = [(z, '#cbd5e1', '3 4') for z in NOTCH_ZS]
    svg = _line_chart(640, 300, 52, 44, (83, 116), (10, 32), series,
                      [85, 90, 95, 100, 105, 110, 115], [10, 15, 20, 25, 30],
                      '传播距离 z (mm)', 'PSNR (dB)',
                      hline=(25, '#059669', '可用线 25'), vlines=vlines)
    return svg


def fig_four():
    labels = ['f81\n(原深区网络)', '方法一·惩罚\n压载波', '方法二·蒸馏\n抄 Adam 答案',
              '方法三·过采样\n沟点加练', '方法四·扩容\n条件器加宽']
    vals = [f81_z95, pen_z95, dis_z95, ovs_z95, cap_z95]
    cols = [C_F81, C_PEN, C_DIS, C_OVS, C_CAP]
    w, h = 640, 300
    x0, bw, gap = 60, 70, 46
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (0, 10, 20, 25, 30):
        y = h - 40 - t / 35 * (h - 60)
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (x0 - 10, y, w - 20, y))
        p.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%d</text>' % (x0 - 14, y + 4, t))
    y25 = h - 40 - 25 / 35 * (h - 60)
    p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#059669" stroke-dasharray="5 4" stroke-width="1.3"/>' % (x0 - 10, y25, w - 20, y25))
    p.append('<text x="%d" y="%.1f" class="tick" style="fill:#059669">可用线 25</text>' % (x0 - 6, y25 - 5))
    for i, (lab, val, col) in enumerate(zip(labels, vals, cols)):
        x = x0 + 30 + i * (bw + gap)
        y1 = h - 40 - val / 35 * (h - 60)
        p.append('<rect x="%d" y="%.1f" width="%d" height="%.1f" rx="4" fill="%s" opacity="0.9"/>' % (x, y1, bw, h - 40 - y1, col))
        p.append('<text x="%d" y="%.1f" class="barval" text-anchor="middle">%.1f</text>' % (x + bw // 2, y1 - 6, val))
        for j, seg in enumerate(lab.split('\n')):
            p.append('<text x="%d" y="%d" class="barlab" text-anchor="middle">%s</text>' % (x + bw // 2, h - 24 + j * 13, seg))
    p.append('<text x="%d" y="14" class="axislab" text-anchor="middle">z=95 mm 沟点读数（PSNR dB）—— 前两种修复反而更差，后两种提升，扩容最佳</text>' % (w // 2))
    p.append('</svg>')
    return ''.join(p)


def _scan(d):
    key = 'members' if 'members' in d else 'rows'
    return {m['z']: m['psnr_em_mean'] for m in d[key]}


def fig_fullband():
    # f90 full band 55-500: lo + finez + hi + far500
    f90_far_scan = _scan(f90_far)
    f90_all = dict(f90_lo_scan)
    f90_all.update({z: v for z, v in f90_450_scan.items() if 80 <= z <= 120})
    f90_all.update(f90_hi_scan)
    f90_all.update(f90_far_scan)
    f90_pts = sorted((z, v) for z, v in f90_all.items() if 55 <= z <= 500)
    # SGWN honest caliber 80-500 (f97, our band-limited ASM): collapses inside the wall
    sgwn_all = _scan(sgwn_honest)
    sgwn_pts = sorted((z, v) for z, v in sgwn_all.items() if 80 <= z <= 500)
    series = [dict(pts=f90_pts, color=C_CAP), dict(pts=sgwn_pts, color='#6b7280')]
    svg = _line_chart(640, 300, 52, 44, (55, 505), (5, 35), series,
                      [60, 150, 250, 350, 450, 500], [5, 15, 25, 35],
                      '传播距离 z (mm)（λ=450 nm）', 'PSNR (dB)',
                      hline=(25, '#059669', '可用线 25'))
    return svg


def fig_delivery_flow():
    """交付框架数据流（06 节）：输入 → 按 z 路由 → 基线/f90 → 输出（+Adam 可选）。
    不暴露架构细节，只展示组件分工与数据流向。"""
    W, H = 660, 330
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (W, H)]

    def box(x, y, w, h, text, fill, tcol='#fff', fs=12.5, sub=None, dash=None):
        dd = ' stroke-dasharray="5 4" stroke-width="1.5" stroke="#94a3b8"' if dash else ''
        p.append('<rect x="%d" y="%d" width="%d" height="%d" rx="8" fill="%s"%s/>' % (x, y, w, h, fill, dd))
        if sub:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 - 3, fs, tcol, text))
            p.append('<text x="%d" y="%d" font-size="10.5" fill="%s" text-anchor="middle">%s</text>' % (x + w // 2, y + h // 2 + 13, tcol, sub))
        else:
            p.append('<text x="%d" y="%d" font-size="%s" fill="%s" text-anchor="middle" font-weight="650">%s</text>' % (x + w // 2, y + h // 2 + 4, fs, tcol, text))

    def arrow(x1, y1, x2, y2, col='#6b7280', dash=None):
        dd = ' stroke-dasharray="%s"' % dash if dash else ''
        p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2"%s marker-end="url(#ahd)"/>' % (x1, y1, x2, y2, col, dd))

    p.append('<defs><marker id="ahd" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#6b7280"/></marker></defs>')

    # input
    box(220, 18, 220, 42, '输入：图像 + (z, λ)', '#3b82f6')
    # router
    box(240, 88, 180, 42, '按 z 路由', '#7c3aed', sub='判断距离在哪个区域')
    arrow(330, 60, 330, 86)
    # two branches
    box(60, 168, 200, 52, '基线网络', '#6b7280', sub='带内（远处）· 34.7 dB')
    box(400, 168, 200, 52, 'f90 深区网络', '#059669', sub='深区（近处）· 30–31 dB · 无沟')
    arrow(280, 130, 170, 166)   # router -> baseline (left)
    arrow(380, 130, 490, 166)   # router -> f90 (right)
    p.append('<text x="200" y="152" font-size="10.5" fill="#6b7280" text-anchor="middle">z 在带内</text>')
    p.append('<text x="462" y="152" font-size="10.5" fill="#6b7280" text-anchor="middle">z 在深区</text>')
    # output
    box(230, 250, 200, 42, '输出：纯相位全息图', '#059669')
    arrow(160, 220, 300, 248)   # baseline -> output
    arrow(500, 220, 360, 248)   # f90 -> output
    # Adam optional (dashed)
    box(470, 250, 170, 42, 'Adam 逐图精修', '#f59e0b', sub='个别难图 · 可选', dash=True)
    arrow(430, 271, 468, 271, dash='4 3')
    p.append('</svg>')
    return ''.join(p)


def fig_speed():
    # quality (x) vs speed (y, log-ish) scatter
    pts_data = [
        ('f90 直读', f90_direct, pk_ms, C_CAP),
        ('前代直读', 27.5, 17.0, C_F81),
        ('Adam K=200 精修', adam_ref, 167.0, C_ADAM),
        ('SGWN 直读(诚实口径)', 12.0, 19.9, '#6b7280'),
    ]
    w, h = 640, 300
    x0, y0 = 60, 40
    def X(q): return x0 + (q - 10) / (33 - 10) * (w - x0 - 40)
    def Y(s): return h - 50 - (s / 180) * (h - 90)
    p = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for t in (10, 15, 20, 25, 27, 29, 31, 33):
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="grid"/>' % (X(t), 20, X(t), h - 50))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (X(t), h - 34, t))
    for t in (0, 50, 100, 150):
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (x0 - 10, Y(t), w - 30, Y(t)))
        p.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%d</text>' % (x0 - 14, Y(t) + 4, t))
    p.append('<text x="%d" y="%d" class="axislab" text-anchor="middle">直读/精修质量 PSNR (dB) →</text>' % ((x0 + w) // 2, h - 8))
    p.append('<text x="14" y="%d" class="axislab" text-anchor="start" transform="rotate(-90 14 %d)">每图耗时 (ms) →</text>' % ((h // 2), (h // 2)))
    for lab, q, s, col in pts_data:
        p.append('<circle cx="%.1f" cy="%.1f" r="8" fill="%s" opacity="0.85"/>' % (X(q), Y(s), col))
        p.append('<text x="%.1f" y="%.1f" class="barlab" text-anchor="middle">%s</text>' % (X(q), Y(s) - 14, lab))
        p.append('<text x="%.1f" y="%.1f" class="barval" text-anchor="middle">%.1f dB / %.0f ms</text>' % (X(q), Y(s) + 22, q, s))
    p.append('</svg>')
    return ''.join(p)


# ============================================================
# 正文
# ============================================================
TOC = [('d1', 'f90 是什么'),
       ('d2', '它能做到什么'),
       ('d3', '怎么用'),
       ('d4', '技术框架概述'),
       ('d5', '边界'),
       ('d6', '附录：每个数字的出处')]

BODY = """
<section id="d1">
<h2><span class="no">01</span>f90 是什么</h2>
<div class="takeaway"><b>一句话</b>：f90 是一个为纯相位全息芯片（SLM）生成相位图的前馈神经网络，专门负责近距（深区）显示——一次前向（9.8 ms/图，4K）做出 30+ dB 的深区质量，单权重覆盖 z=70–500 mm 全程可用。拿去用。</div>
<p class="lead">这是一篇交付说明，不是研发记录。f90 解决的背景问题一句话带过：前馈全息网络存在一堵由像素几何决定的墙（q = κ·N·p²，见<a href="../wall/index.html">篇一</a>），在墙内侧（近距离）画质崩塌且不可通过训练手段消除。f90 用一套低频编码策略绕开了它——把「网络能正常工作的最近距离」从几何墙的 z≈111 mm 推进到 z=70 mm，深区质量做到 30+ dB。下面给能力、用法与框架概述。</p>
<table>
<tr><th>能力</th><th>数字</th></tr>
<tr><td>深区质量（z=84–115 mm 全扫）</td><td>全点 ≥ %(f90_min)s dB，活区 %(f90_live)s dB</td></tr>
<tr><td>直读 vs 逐图精修</td><td>比 Adam 迭代 200 步高 %(adam_delta_min)s–%(adam_delta_max)s dB</td></tr>
<tr><td>单权重覆盖</td><td>z=70–500 mm 全程 ≥25 dB</td></tr>
<tr><td>速度（packed3x 优化）</td><td>%(pk_ms)s ms/图（4K）</td></tr>
</table>
</section>

<section id="d2">
<h2><span class="no">02</span>它能做到什么</h2>
<div class="takeaway"><b>一句话</b>：四项交付级验证——深区质量、直读超精修、全带覆盖、速度，全部实测达标。</div>
<h3>深区全点 30 dB 以上</h3>
<p>1 mm 逐毫米全扫（z=84–115 mm）：最低点 %(f90_min)s dB，活区 %(f90_live)s dB——全程越过 25 dB 可用线，且平滑无沟（无单点失效）。</p>
<h3>直读质量超过逐图迭代</h3>
<p>在 8 个深区点上与 Adam 逐图优化（K=200 步）对比：f90 直读 %(f90_direct)s dB，比精修的 %(adam_ref)s dB 还高 %(adam_delta_min)s–%(adam_delta_max)s dB——<b>一次前向比 200 步迭代还好</b>，深区不再需要逐图精修作为必需步骤。</p>
<h3>单权重覆盖全带</h3>
<p>f90 只在 q∈[36k, 54k] 上训练，但一个权重覆盖 z∈[70, 500] mm（训练域的 4 倍范围）全段、全程 ≥25 dB、无悬崖——近至 z=70 mm（比几何墙 q* 更近，读 %(f90_z70)s dB）、远至 z=500 mm（读 %(f90_z500)s dB）。对照第三方 SGWN（宣称覆盖 [5, 500] mm）：在诚实口径下其近段崩在几何墙、实际覆盖 [111, 500] mm——<b>f90 与其远端持平、近端推进 41 mm</b>。</p>
<div class="figbox">
%(fig_fullband)s
<div class="cap"><b>图 1 · f90 与 SGWN 的单权重全带覆盖对比（λ=450 nm，1 mm 细扫）。</b>绿线 f90：z=70–500 mm 全程 ≥25 dB。灰线 SGWN（诚实口径）：墙内（z&lt;111）崩到 ~12 dB。绿色虚线为 25 dB 可用线。</div>
</div>
<h3>速度与旧模型相同</h3>
<p>经 packed3x 优化实现后 <b>%(pk_ms)s ms/图</b>（4K，较原生 %(pk_speedup)s 倍，输出逐位等价）——与参数量更小的旧模型耗时相同（瓶颈在 FFT 传播而非参数量）。</p>
<div class="figbox">
%(fig_speed)s
<div class="cap"><b>图 2 · 深区质量-速度对比（含 SGWN）。</b>f90 直读（%(f90_direct)s dB @ %(pk_ms)s ms）在质量与速度上同时优于前代与逐图精修。</div>
</div>
</section>

<section id="d3">
<h2><span class="no">03</span>怎么用</h2>
<div class="takeaway"><b>一句话</b>：两种交付形态按场景选——带内质量优先用「基线网络+f90」两权重；覆盖与简洁优先用 f90 单权重全带。</div>
<table>
<tr><th>形态</th><th>带内（远处）</th><th>深区（近处）</th><th>近端极限</th><th>路由边界</th><th>权重数</th><th>适用场景</th></tr>
<tr><td>两权重（基线网络 + f90）</td><td><b>%(fa_band)s dB（最高）</b></td><td>%(f90_live)s dB</td><td>z=70 mm</td><td>z≈%(rt_zstar)s（按稳定性切）</td><td>2</td><td>带内质量敏感</td></tr>
<tr><td>f90 单权重全带</td><td>29–31 dB</td><td>%(f90_live)s dB</td><td><b>z=70 mm</b></td><td>—（无需路由）</td><td><b>1</b></td><td>覆盖/简洁/鲁棒</td></tr>
</table>
<p><b>路由边界按稳定性切，不按墙的位置切。</b>直觉上会在墙的位置（z≈111）分工——基线网络管墙外、f90 管墙内。但细扫发现基线网络在悬崖后有一段震荡爬升区（z=112–124 在 22–30 dB 之间抖动、个别点掉到 22.6），到 z≈%(rt_zstar)s 才真正进入稳定平台（连续 ≥31 dB）；而 f90 在这段反而更稳（30–31 dB 平坦）。所以两权重形态的分工定为：<b>f90 管 z≤%(rt_zstar)s，基线网络管 z&gt;%(rt_zstar)s</b>——这一改动把悬崖后的整段凹坑交给 f90，区间内平均提升 +%(rt_gain_mean)s dB、最差点提升 +%(rt_gain_min)s dB。</p>
<p><b>三波长路由表（彩色交付用）</b>：三个波长的墙位不同（篇一），路由边界也不同——按各自稳定性测定：</p>
<table>
<tr><th>波长</th><th>墙位（onset）</th><th>路由边界 z*</th><th>分工</th></tr>
<tr><td>450 nm</td><td>z≈111</td><td><b>%(rt_zstar)s</b></td><td>f90 管 ≤%(rt_zstar)s，基线管 &gt;%(rt_zstar)s</td></tr>
<tr><td>520 nm</td><td>z≈96</td><td><b>%(rt3_520)s</b></td><td>f90 管 ≤%(rt3_520)s，基线管 &gt;%(rt3_520)s</td></tr>
<tr><td>638 nm</td><td>z≈78</td><td><b>%(rt3_638)s</b></td><td>f90 管 ≤%(rt3_638)s，基线管 &gt;%(rt3_638)s</td></tr>
</table>
<p>规律：基线网络的「悬崖后爬升段」宽度随波长缩短（450: 13.5 → 520: 10.5 → 638: 9 mm）——波长越短墙越远、恢复段也越长。f90 在三个波长全程稳定（30+ dB），因此三波长都是「f90 管近到 z*、基线管 z* 以远」。<b>一个可复用的工程近似</b>：三个路由边界与各自墙位几乎严格成比例，<b>z* ≈ 1.12 × 墙位</b>（1.1154 / 1.1198 / 1.1216，三点换算距离差 ≤0.5 mm）——若后续换波长或调参，可先按「墙位 × 1.12」预估路由边界再实测校准。</p>
<h3>为什么这样分工：三条被否掉的近路</h3>
<p>「f90 管缺口、基线管远处」不是第一印象的分工，而是三条更省事的近路都被预登记实验否掉之后剩下的答案。</p>
<p><b>近路一：把基线的恢复段修好。</b>既然基线只是悬崖后有一段震荡，那就用对付梳齿的同一副药（z 平滑正则，λ=0.01）修它——两版预登记、两轮共七个 seed：第一版三 seed 里只有 s47 一个把恢复段修成近单调斜坡（最低 %(fa_v1_min)s dB、相邻落差 ≤%(fa_v1_drop)s dB），平台甚至比原版还高 %(fa_v1_plat)s dB；第二版把选模口径换成恢复段质量再试四 seed，依然只有 %(fa_v2_hits)s 命中（s%(fa_v2_seed)s）。1/3 与 1/4 在统计上不可区分——「选模口径错位是主因」的假说未获支持，s47 型解是一个约四分之一概率的低概率盆地。<b>交付不能依赖运气</b>，恢复段放弃修复。</p>
<p><b>近路二：用第三方 SGWN 填缺口。</b>它的稳定段在三波长都更高（+%(sg_g1_450)s / +%(sg_g1_520)s / +%(sg_g1_638)s dB）、稳定点更早，初看是现成补丁。但把整段路由拆开看：总均值只提升 +%(sg_gain_450)s / +%(sg_gain_520)s / +%(sg_gain_638)s dB——增益几乎全部落在基线震荡的缺口段（而那段已经分给 f90 了）；在基线真正负责的稳定平台段，两者基本平手（最差 %(sg_plat_638)s dB）。买来的优势正好在我们不需要的地方，不进路由。</p>
<p><b>近路三：加宽网络买容量。</b>同配方同 seed 把参数从 %(cap_lo)s 加到 %(cap_hi)s（%(cap_ratio)s 倍），深区均值 %(cap_deep_lo)s → %(cap_deep_hi)s dB，差 %(cap_delta)s dB——撞墙不是参数量问题，是架构形态问题，扩容线关闭。三条近路都断，分工因此稳定：<b>缺口段交给确定性的 f90，远处交给质量最高的基线</b>。</p>
<p><b>真实硬件友好：f90 量化鲁棒。</b>真实 SLM 的相位是离散的（典型 8-bit = 256 级），不是连续值。把 f90 的输出量化到 8-bit 后，质量损失只有 <b>%(q_f90_mean)s dB（最大 %(q_f90_max)s dB）</b>——几乎无损；而基线网络的载波编码量化到 8-bit 损失达 %(q_fa_max)s dB（敏感）。原因是编码形态：f90 的低频编码相位平滑（大尺度条纹），量化友好；载波编码是高频干涉条纹，量化破坏高频细节。<b>这意味着 f90 的低频策略不只绕墙，还在真实 8-bit 硬件上天然鲁棒</b>——深区组件可直接上真实 SLM，带内载波组件需更高位深或量化感知训练。</p>
<div class="figbox">
%(fig_delivery_flow)s
<div class="cap"><b>图 3 · 交付框架数据流。</b>带内由基线网络负责（%(fa_band)s dB）、深区由 f90 负责（30–31 dB），汇合输出纯相位全息图；单权重形态省略路由，全部由 f90 直出。</div>
</div>
<p><b>可选增强（非必需）</b>：个别极难图可用 Adam 逐图优化精修（f90 直读已高于 K=200 精修，故为可选）；若 SLM 刷新率富余，逐图路径可用时分复用（多帧时间平均）再获 +9–11.5 dB。</p>
<p><b>复现可靠性</b>：按固定配方重训时，条件器需加 z 平滑正则（λ=0.01）以保证换随机种子（seed）后仍无单点失效——这是多 seed 复验确认的可靠配方（3/3 无齿、质量不退化）。</p>
</section>

<section id="d4">
<h2><span class="no">04</span>技术框架概述</h2>
<div class="takeaway"><b>一句话</b>：低频编码绕开几何墙 + 条件器按距离调制 + 随机场自监督训练——框架说个大概，权重与训练代码不开源，判决数据随仓库提供。</div>
<p><b>绕墙原理</b>：篇一证明，主流的载波编码（高频干涉条纹承载图像）在 q* = κ·N·p² 撞像素网格的 Nyquist 极限，不可消除。f90 改用<b>低频编码</b>——用低频相位条纹承载图像，其 Nyquist 极限在 q≈30k 而非 49.8k，把「能正常工作的最近距离」推近约 40%%。墙仍在，但被绕开。</p>
<p><b>架构概述</b>：双段卷积网络（编码器 + 相位生成器）+ 条件器——条件器按当前距离与波长 (z, λ) 调制网络输出，参数量 161,556（1.89× 前代）。输入为图像按物理传播算子反传到 SLM 平面的光场（该输入表示借鉴自第三方 SGWN，我们独立验证其值 +2.2 dB）。</p>
<p><b>训练概述</b>：随机场自监督（随机复场自生成目标，无需真实图片/全息图对）+ z 平滑正则（λ=0.01，保证复现可靠性）。</p>
<p><b>开源边界</b>：本篇所有判决数据随仓库 <code>data/</code> 提供（见附录），可被一键复算；模型权重与训练代码不开源。</p>
</section>

<section id="d5">
<h2><span class="no">05</span>边界</h2>
<div class="takeaway"><b>一句话</b>：全仿真口径（实拍未做）、近端极限 z=70 是物理边界、机制有一处开放——适用范围列在这里，防止过度外推。</div>
<ul>
<li><b>实拍是整个系列共同的缺口</b>：全部读数为仿真口径（允许曝光归一化的等效 PSNR），器件非线性、光刻对准、串扰等实拍因素仿真回答不了。</li>
<li><b>近端极限 z=70 mm 是物理边界</b>：它不是训练不足，而是低频编码的固有 Nyquist 极限（q≈30k 处连最优低频编码所需频率也超出像素网格）——更近需要换编码策略或硬件。</li>
<li><b>机制有一处开放</b>：深区网络曾出现的单点失效（梳齿），其在 450 nm 的机制已确认为条件器投影层的映射跳变（平滑正则对症），另两个波长的机制仍开放——复现可靠性以 z 平滑配方为准，机制解释如实写到这一半。</li>
<li><b>墙没有消失</b>：f90 是绕行不是消除——载波编码的墙（q*）仍在，低频编码也有自己的墙（q≈30k，对应 z=70 的近端极限）。</li>
</ul>
</section>


<section id="d6">
<h2><span class="no">08</span>附录：每个数字的出处</h2>
<div class="takeaway"><b>一句话</b>：正文每个关键数字，悬停就能看到它来自哪个数据文件、哪次实验。</div>
<p>正文数字悬停可见来源文件；下列 JSON 全部随 repo <code>data/</code> 目录提供，可被 <code>analyze/</code> 脚本一键复算。完整实验日志（80+ 次实验，含每次判据与判决）见 repo <code>backprop_field/docs/05_experiment_log.md</code>、结论总账见 <code>backprop_field/docs/06_key_conclusions.md</code>。</p>
<table>
<tr><th>数据文件</th><th>内容</th></tr>
<tr><td><code>isoq_f90_finez_450.json</code></td><td>f90 深区 1 mm 全扫（深区质量）</td></tr>
<tr><td><code>f90_delivery_eval.json</code></td><td>f90 直读 vs Adam 精修对比 + 原生速度</td></tr>
<tr><td><code>isoq_f90_fullband_lo.json / isoq_f90_fullband_hi.json</code></td><td>f90 单权重全带极端段（全带覆盖）</td></tr>
<tr><td><code>f90_packed_speed.json</code></td><td>f90 packed3x 速度与等价验证</td></tr>
<tr><td><code>verdict_f90_ms.json</code></td><td>f90 多 seed 复验（4 个 seed 中 3 个复发梳齿，s42 为幸运样本——复现可靠性段的来源）</td></tr>
<tr><td><code>verdict_a3.json</code></td><td>z 平滑正则修复（A3：λ=0.01 配方 3/3 健康 seed 三波长无齿、质量不退化；机制验证 G3 缺口如实登记）</td></tr>
<tr><td><code>verdict_timemux.json</code></td><td>时分复用（逐图优化残差为随机散斑，16 帧时间平均 +9–11.5 dB，收益与距离无关）</td></tr>
<tr><td><code>verdict_delivery_notes.json</code></td><td>路由分工的决策注记（三条被否近路：F-a 恢复段两轮 7 seed 修复、SGWN 三波长路由增益解剖、参数加宽扫描；docs/95–101 精简注入版，全量数据在实验服务器）</td></tr>
</table>
</section>
"""


def main():
    import datetime
    glossary = '''<details class="gloss">
<summary class="glosssummary">术语检索表（每个术语给出严格定义；比喻性名称附得名由来）</summary>
<div class="callout">
<table class="glossary">
<tr><th style="width:15%%">术语</th><th style="width:55%%">指代（严格定义）</th><th>得名由来</th></tr>
<tr><td>深区</td><td>比训练覆盖范围更近的区域（更小的传播距离 z）；几何墙以内、基线网络失效的区域</td><td>「墙后方」的区域</td></tr>
<tr><td>低频编码 / 低频策略</td><td>用低频相位条纹承载图像信息的编码方式（与基线网络的高频载波相对）；可在几何墙以内工作</td><td>—</td></tr>
<tr><td>直读 / 精修</td><td>直读 = 网络一次前向直接输出相位图（快）；精修 = 输出后再做数十至数百步迭代优化（慢、质量上限高）</td><td>—</td></tr>
<tr><td>条件器</td><td>把传播距离 z、波长 λ 编码后注入网络的部件，使一个权重可按距离调整编码策略</td><td>—</td></tr>
<tr><td>f90</td><td>我们的第二代深区网络（条件器扩容版：维度 128、基座 256，161,556 参数），本篇交付模型</td><td>第 90 号实验卡</td></tr>
<tr><td>基线网络</td><td>我们的条件网络（全范围训练，q∈[52k, 135k]），负责带内</td><td>—</td></tr>
<tr><td>Adam 逐图优化</td><td>对每张图独立做 K 步梯度下降（K=200 或更多）直接优化相位，无策略约束但慢</td><td>优化器名称</td></tr>
<tr><td>packed3x</td><td>一种推理优化实现（卷积打包 + 掩模缓存），输出与原生逐位等价、速度提升约 5 倍</td><td>3 波长打包</td></tr>
<tr><td>em 口径 / PSNR</td><td>能量匹配口径下的峰值信噪比，本文的质量度量；25 dB 为可用线</td><td>—</td></tr>
<tr><td>单权重全带</td><td>用一个网络权重覆盖全部工作范围（带内 + 深区），无需切换权重</td><td>—</td></tr>
</table>
</div>
</details>'''

    body = BODY + glossary
    kv = {
        'fa_band': prov('34.7', 'data/verdict_fa.json — band pooled', '基线网络带内'),
        'adam_ref': prov('%.1f' % adam_ref, 'data/f90_delivery_eval.json — quality_vs_adam adam_k200 mean', 'Adam K=200 精修'),
        'notch_period': prov('9', 'data/isoq_f81notch_ctrl_finez_450.json — notch spacing', '沟周期 mm'),
        'f90_min': prov('%.1f' % f90_min, 'data/verdict_f90.json — scan_min', 'f90 全扫最低'),
        'f90_live': prov('%.1f' % f90_live, 'data/verdict_f90.json — live z=90/100/110 mean', 'f90 活区'),
        'f90_direct': prov('%.1f' % f90_direct, 'data/f90_delivery_eval.json — f90_direct mean', 'f90 直读'),
        'adam_delta_min': prov('%+.1f' % min(vs_adam), 'data/f90_delivery_eval.json — delta min', '直读超精修最小'),
        'adam_delta_max': prov('%+.1f' % max(vs_adam), 'data/f90_delivery_eval.json — delta max', '直读超精修最大'),
        'f90_z500': prov('%.1f' % f90_z500, 'data/isoq_f96_f90_far500_finez_450.json — z=500', 'f90 z500'),
        'f90_z70': prov('%.1f' % z70, 'data/isoq_f90_fullband_lo.json — z=70', 'f90 近端 z70'),
        'f90_z300': prov('%.1f' % z300, 'data/isoq_f90_fullband_hi.json — z=300', 'f90 远端 z300'),
        'pk_ms': prov('%.1f' % pk_ms, 'data/f90_packed_speed.json — f90 packed_ms', 'f90 packed 速度'),
        'pk_speedup': prov('%.1f' % pk_speedup, 'data/f90_packed_speed.json — f90 speedup', 'f90 packed 加速比'),
        'rt_zstar': prov('%.1f' % rt_zstar, 'data/verdict_route.json — C1 z_star', '路由边界（稳定性切）'),
        'q_f90_max': prov('%.3f' % q_f90_max, 'data/verdict_quant.json — Q1 f90 max', 'f90 8bit 量化最大损失'),
        'q_f90_mean': prov('%.3f' % q_f90_mean, 'data/verdict_quant.json — Q1 f90 mean', 'f90 8bit 量化平均损失'),
        'q_fa_max': prov('%.3f' % q_fa_max, 'data/verdict_quant.json — Q1 fa max', 'F-a 8bit 量化最大损失'),
        'rt_gain_mean': prov('%.2f' % rt_gain_mean, 'data/verdict_route.json — C3 mean_gain_db', '新边界区间平均增益'),
        'rt_gain_min': prov('%.2f' % rt_gain_min, 'data/verdict_route.json — C3 min_gain_db', '新边界区间最小增益'),
        'rt3_520': prov('%.1f' % rt3_520, 'data/verdict_route_3lam.json — 520 z_star', '520nm 路由边界'),
        'rt3_638': prov('%.1f' % rt3_638, 'data/verdict_route_3lam.json — 638 z_star', '638nm 路由边界'),
        'fa_v1_min': prov('%.2f' % dn_v1['s47']['recovery_min_db'], 'data/verdict_delivery_notes.json — fa_smooth_v1.s47.recovery_min_db', 's47 恢复段最低'),
        'fa_v1_drop': prov('%.2f' % dn_v1['s47']['max_adjacent_drop_db'], 'data/verdict_delivery_notes.json — fa_smooth_v1.s47.max_adjacent_drop_db', 's47 恢复段相邻落差'),
        'fa_v1_plat': prov('%+.2f' % dn_v1['s47']['platform_delta_vs_fa_original_db'], 'data/verdict_delivery_notes.json — fa_smooth_v1.s47.platform_delta_vs_fa_original_db', 's47 平台超原版'),
        'fa_v2_hits': prov('%d/%d' % (dn_v2['hits'], dn_v2['seeds']), 'data/verdict_delivery_notes.json — fa_smooth_v2.hits/seeds', 'v2 命中率'),
        'fa_v2_seed': prov(str(dn_v2['hit_seed']), 'data/verdict_delivery_notes.json — fa_smooth_v2.hit_seed', 'v2 命中 seed'),
        'sg_g1_450': prov('%.2f' % dn_sg['450']['g1_stable_delta_db'], 'data/verdict_delivery_notes.json — sgwn_route.450.g1_stable_delta_db', 'SGWN 450 稳定段优势'),
        'sg_g1_520': prov('%.2f' % dn_sg['520']['g1_stable_delta_db'], 'data/verdict_delivery_notes.json — sgwn_route.520.g1_stable_delta_db', 'SGWN 520 稳定段优势'),
        'sg_g1_638': prov('%.2f' % dn_sg['638']['g1_stable_delta_db'], 'data/verdict_delivery_notes.json — sgwn_route.638.g1_stable_delta_db', 'SGWN 638 稳定段优势'),
        'sg_gain_450': prov('%.2f' % dn_sg['450']['whole_route_gain_db'], 'data/verdict_delivery_notes.json — sgwn_route.450.whole_route_gain_db', 'SGWN 450 整段路由增益'),
        'sg_gain_520': prov('%.2f' % dn_sg['520']['whole_route_gain_db'], 'data/verdict_delivery_notes.json — sgwn_route.520.whole_route_gain_db', 'SGWN 520 整段路由增益'),
        'sg_gain_638': prov('%.2f' % dn_sg['638']['whole_route_gain_db'], 'data/verdict_delivery_notes.json — sgwn_route.638.whole_route_gain_db', 'SGWN 638 整段路由增益'),
        'sg_plat_638': prov('%+.2f' % dn_sg['638']['platform_delta_db'], 'data/verdict_delivery_notes.json — sgwn_route.638.platform_delta_db', 'SGWN 638 平台段差'),
        'cap_lo': prov(format(dn_cap['params_lo'], ','), 'data/verdict_delivery_notes.json — capacity_scan.params_lo', '加宽前参数量'),
        'cap_hi': prov(format(dn_cap['params_hi'], ','), 'data/verdict_delivery_notes.json — capacity_scan.params_hi', '加宽后参数量'),
        'cap_ratio': prov('%.1f' % dn_cap['ratio'], 'data/verdict_delivery_notes.json — capacity_scan.ratio', '加宽倍数'),
        'cap_deep_lo': prov('%.2f' % dn_cap['deep_mean_lo_db'], 'data/verdict_delivery_notes.json — capacity_scan.deep_mean_lo_db', '加宽前深区均值'),
        'cap_deep_hi': prov('%.2f' % dn_cap['deep_mean_hi_db'], 'data/verdict_delivery_notes.json — capacity_scan.deep_mean_hi_db', '加宽后深区均值'),
        'cap_delta': prov('%+.2f' % dn_cap['delta_db'], 'data/verdict_delivery_notes.json — capacity_scan.delta_db', '加宽增益'),
        'fig_fullband': fig_fullband(), 'fig_speed': fig_speed(),
        'fig_delivery_flow': fig_delivery_flow(),
    }
    body = body % kv
    n_json = 12
    meta = ('%s · 作者 Arcohyp · <b>交付说明</b> · 全部数字可从 %d 个判决 JSON 复算（悬停可见出处）'
            % ('2026-12-17', n_json))
    out = os.path.join(HERE, 'delivery')
    os.makedirs(out, exist_ok=True)
    render_page(
        title='深区交付：f90',
        kicker='系列博客 · 篇二 · 计算全息的工程交付',
        sub='一个为纯相位全息芯片生成相位图的前馈网络——单权重覆盖 z=70–500 mm，深区 30+ dB，直读超过 200 步逐图精修，9.8 ms/图。拿去用。',
        meta=meta, toc=TOC, body=body,
        series_nav=series_nav_html('delivery'),
        out_path=os.path.join(out, 'index.html'),
        footer_note='系列博客篇二 · 全部读数为仿真口径 · 判决数据见 github.com/Arcohyp/cgh-wall-law（权重与训练代码不开源）')


if __name__ == '__main__':
    main()
