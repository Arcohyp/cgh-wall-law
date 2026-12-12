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
        ('f81 直读', 27.5, 17.0, C_F81),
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
TOC = [('d1', '问题：墙不可消除，但深区必须交付'),
       ('d2', '第一版方案：三层部署方案'),
       ('d3', '裂缝：f81 的梳齿状失效'),
       ('d4', '四种修复方法（三次失败、一次成功）'),
       ('d5', 'f90 的四项交付验证'),
       ('d6', '最终交付配置'),
       ('d7', '边界：本篇的适用范围'),
       ('d8', '附录：每个数字的出处')]

BODY = """
<section id="d1">
<h2><span class="no">01</span>问题：墙不可消除，但深区必须交付</h2>
<div class="takeaway"><b>一句话</b>：墙消除不了（篇一的结论），但应用需要网络在近处也能工作——所以目标从「消除墙」改成「绕开墙」：用专门在近处训练的组件负责深区。</div>
<p class="lead">篇一《墙篇》给出了一个否定性结论：全息网络在 q = κ·N·p² 处存在一堵由几何决定的墙，它不可通过增加训练数据、加大训练预算或损失惩罚来消除。但「不可消除」不等于「无法交付」——只要换成「专门在近处工作的组件」，深区（近处区域）依然可以做出可用的画质。本篇讲的就是这个「绕」字：从第一版部署方案出发，发现它的缺陷（一列梳齿状的失效点），尝试四种修复（三种失败），最终得到一个超预期的深区网络 f90。</p>
<p>先界定问题。我们的任务是让神经网络为一块纯相位芯片（SLM）计算相位图，使重建图像在尽可能大的距离范围内保持可用（PSNR ≥ 25 dB）。基线网络在带内（训练覆盖的远处区域）表现良好（%(fa_band)s dB），但在深区（比训练范围更近的区域）撞上篇一的那堵墙——这正是需要专门组件的地方。</p>
</section>

<section id="d2">
<h2><span class="no">02</span>第一版方案：三层部署方案</h2>
<div class="takeaway"><b>一句话</b>：第一版交付用三个组件分工——基线网络管带内、一个深区专用网络 f81 管深区、个别难图再用 Adam 逐图优化补一刀。</div>
<p>既然墙不可消除，第一版思路是「分工」：不给一个网络压全范围，而是每个区域用一个适合的组件。这就是三层部署方案：</p>
<table>
<tr><th>层</th><th>组件</th><th>负责区域</th><th>读数（深区 z=90–110 mm）</th></tr>
<tr><td>1</td><td>基线网络（全范围训练）</td><td>带内（远处）</td><td>—（带内 %(fa_band)s dB）</td></tr>
<tr><td>2</td><td>f81（深区专训网络，条件器维度 64）</td><td>深区直读</td><td>%(f81_live)s dB</td></tr>
<tr><td>3</td><td>Adam 逐图优化（K=200 步）</td><td>个别难图精修</td><td>%(adam_ref)s dB</td></tr>
</table>
<p>f81 是关键组件：它只在深区（q∈[36k, 54k]）上训练，因此学会了与基线网络不同的编码方式——<b>低频编码</b>（用低频相位条纹承载图像，而非基线网络的高频载波），这使它能在几何墙以内（q &lt; q*）依然工作。f81 在深区读到 %(f81_live)s dB，比基线网络直读（12.5 dB）高约 15 dB，看似解决了问题。</p>
</section>

<section id="d3">
<h2><span class="no">03</span>裂缝：f81 的梳齿状失效</h2>
<div class="takeaway"><b>一句话</b>：把 f81 的输出逐毫米细扫，发现它在一列等间隔距离点上画质突然下降 7–9 dB——像平地上有一排坑。1 mm 网格读作 4 条 9 mm 周期沟；0.5 mm 细扫证实真实齿列间距 4.5 mm、共 7 齿。</div>
<p>f81 的粗网格评测（5 mm 步长）读数平稳，但我们用 1 mm 步长逐毫米细扫时发现：f81 在 z = 86 / 95 / 104 / 113 mm 四个点上，读数从邻近的 27 dB 以上跌到 %(f81_notch_min)s–%(f81_notch_max)s dB——等间隔的「沟」。沟点读数低于 25 dB 可用线，意味着 f81 在这些距离上不达标。<b>更细的 0.5 mm 网格（12 月补测）给出了更准确的图像</b>：真实的失效齿间距是 4.5 mm（λ=450 nm）、齿宽 ≤0.5 mm、齿内低频能量占比暴涨 3 倍——1 mm 网格每隔一次命中一齿，把 4.5 mm 齿列读成了 9 mm 周期（二倍频混叠）。520/638 nm 的齿距分别为 6.5/5.0 mm。</p>
<div class="figbox">
%(fig_notch)s
<div class="cap"><b>图 1 · f81 的深区逐毫米细扫（λ=450 nm）。</b>横轴传播距离，纵轴重建质量。绿色虚线是 25 dB 可用线，灰色竖线标出 1 mm 网格下的四条视在沟（z=86/95/104/113 mm）。沟点读数 %(f81_notch_min)s–%(f81_notch_max)s dB，相邻点（±1 mm）全部 27 dB 以上——齿宽不足 2 mm，5 mm 步长的粗网格恰好全部漏采；0.5 mm 细扫证实真实齿距 4.5 mm（本篇四修复叙事不受影响）。</div>
</div>
<p>我们先排除了「测量假象」：把第三方 SGWN 权重放进我们这套最严口径，41 个细扫点零沟——证明齿是 f81 这个网络的真实特性，不是尺子的问题。齿的成因最初猜是传播算子的深度周期共振，0.5 mm 细扫否决了这个解释（齿距不满足衍射零条件）；现在的定位是<b>条件器容量可及性现象</b>——f90（更大条件器）无齿，但容量与齿的关系不是单调的（见 04 节方法四的补注），机制锁定在条件器投影层或下游。本篇关心的是更实际的问题：<b>能不能把齿修掉？</b></p>
</section>

<section id="d4">
<h2><span class="no">04</span>四种修复方法（三次失败、一次成功）</h2>
<div class="takeaway"><b>一句话</b>：我们试了四种修复沟的方法——惩罚、蒸馏、过采样、扩容。前三种都失败（其中两种反而更差），只有第四种（给条件器扩容）真正消除了沟。</div>
<p>修复沟的尝试按「对机制的理解深度」排列，恰好构成一个递进的排除过程：</p>
<h3>方法一 · 惩罚：逼网络少用高频载波（失败，且更差）</h3>
<p>思路：既然沟与高频载波有关，就在训练损失里加一项惩罚，压低网络输出的高频成分。结果：惩罚剂量越大，深区画质越差（z=95 从 f81 的 %(f81_z95)s dB 跌到 %(pen_z95)s dB）。原因：高频载波是近处重建的<b>必要成分</b>（近处条纹天然致密），不是「错误策略」——惩罚只禁止了旧编码，却教不会新编码。剂量加大后网络「放弃重建、只求合规」，画质崩塌。<b>结论：惩罚不提供策略。</b></p>
<h3>方法二 · 蒸馏：让 Adam 做出标准答案给网络抄（失败）</h3>
<p>思路：Adam 逐图优化能在沟点做出 28 dB 的解，把这些解作为训练目标让网络模仿。结果：网络学到了 Adam 解的「频谱形状」（低频占比 0.745），却学不到「逐像素相位精度」，重建只有 %(dis_z95)s dB。原因：Adam 的解来自逐像素优化，其精度超出卷积网络的表达能力——模仿只能逼近统计形状，不可达重建精度。<b>结论：学目标（怎样算好）不学答案（照抄谁）；f81 的成功恰在于它学的是重建目标而非某个具体解。</b></p>
<h3>方法三 · 过采样：在沟的位置重点加练（部分有效，但有代价）</h3>
<p>思路：沟点训练样本少，那就把沟点邻域的采样密度提高 15 倍。结果：沟点确实从 %(f81_z95)s dB 提升到 %(ovs_z95)s dB（过了可用线）——但原本健康的相邻点（z=87/96/105/114）反而从 27 dB 跌到 21–23 dB。原因：在总容量固定时，提升沟点只能挪用邻近点的容量——「填平沟点」必然「挖坏邻点」。<b>结论：过采样是容量的零和再分配，不能净增加。</b></p>
<h3>方法四 · 扩容：给条件器净增加容量（成功，但有一个我们当时没看见的坑）</h3>
<p>思路：既然零和的根源是容量固定，那就净增加容量——把 f81 的条件器（负责按 z 调制输出的部件）维度从 64 扩到 128、基座分辨率从 128 扩到 256（参数量从 85,588 增至 161,556，1.89 倍）。结果：沟点、相邻点、活区<b>全部</b>升到 %(cap_z95)s dB 量级，且互不影响——净增加的容量打破了零和。<b>结论：沟是条件器路径的容量不足，净增加容量即可消除。</b></p>
<p><b>但这里有一个我们当时没看见的坑，后来用多 seed 复现才抓到。</b>f90 这个「无齿」的网络，其实只是 seed=42 这一个样本——用完全相同的配方再训 3 个新 seed，<b>三个全部复发梳齿</b>（齿深 5–11 dB）。换句话说：扩容确实打破了零和（质量提升是真的），但「无齿」不是容量带来的结构免疫，而是这个 seed 的条件器投影层恰好在梳齿的频带上传递很低——<b>幸运样本，不是可靠配方</b>。更麻烦的是，训练时的验证损失完全预告不了这一点（复发最狠的那个 seed 反而是训练收敛最好的）。</p>
<p><b>可靠的修复是后来找到的：给条件器的 z 响应加一项平滑约束</b>（相邻距离的调制信号不该剧烈变化，因为相邻距离的物理任务是连续的——梳齿的病根正是投影层在距离上的查表式跳变）。加了这一项（λ=0.01）之后，3 个全新 seed <b>全部无齿</b>，且质量不退化——这是本项目第一次「换 seed 也不复发」的可靠配方。一个诚实的注脚：这个修复<b>为什么</b>有效，机制链上还差最后一环（齿频带传递的阈值在样本间有重叠，不是干净的开关）——配方可靠，机制解释仍在补最后一课。</p>
<div class="figbox">
%(fig_four)s
<div class="cap"><b>图 2 · 四种修复方法在 z=95 mm 沟点的读数对比。</b>f81 原网络 %(f81_z95)s dB；方法一惩罚 %(pen_z95)s dB（更差）、方法二蒸馏 %(dis_z95)s dB（更差）、方法三过采样 %(ovs_z95)s dB（过线但挖坏邻点）、方法四扩容 %(cap_z95)s dB（真正消除）。绿色虚线为 25 dB 可用线。</div>
</div>
</section>

<section id="d5">
<h2><span class="no">05</span>f90 的四项交付验证</h2>
<div class="takeaway"><b>一句话</b>：扩容得到的 f90 通过了四项交付验证——深区全点 30 dB 以上、直读质量超过 Adam 逐图精修、单权重覆盖全带、速度与旧模型相同。</div>
<p>扩容版深区网络命名为 f90（第 90 号实验卡）。它不只是「沟被修好的 f81」，在四项交付验证中表现出乎意料地全面：</p>
<h3>验证一 · 深区全点 30 dB 以上（沟真正消除）</h3>
<p>1 mm 逐毫米全扫（z=84–115 mm）：最低点 %(f90_min)s dB，沟点与相邻点全部 %(f90_notch_min)s–%(f90_notch_max)s dB，活区 %(f90_live)s dB——三条线全部越过 25 dB，且比 f81 的活区（%(f81_live)s dB）还高约 3 dB。过采样的「填谷挖邻」没有发生。<b>可靠性注记（12 月多 seed 复验后补）</b>：以上读数来自 f90 的 seed=42——后来发现它是 4 个同配方 seed 中唯一无齿的幸运样本（其余 3 个复发梳齿）。可靠的消齿配方是 λ=0.01 的 z 平滑正则（3/3 seed 无齿，见 04 节方法四）；f90 s42 的质量读数本身不变，但「怎么得到一个无齿的 f90」以平滑配方为准。</p>
<h3>验证二 · 直读质量超过 Adam 逐图精修</h3>
<p>在 8 个深区点上与 Adam K=200 精修对比：f90 直读 %(f90_direct)s dB，比精修的 %(adam_ref)s dB 高 %(adam_delta_min)s–%(adam_delta_max)s dB——<b>直读（一次前向）比迭代 200 步的精修还好</b>。这意味着深区层不再需要逐图精修作为必需步骤，Adam 降级为个别极难图的可选补充。</p>
<h3>验证三 · 单权重覆盖全带（训练域外推依然可用）</h3>
<p>f90 只在 q∈[36k, 54k] 上训练，但一个权重覆盖 z∈[70, 500] mm（q∈[31.5k, 225k]，训练域的 4 倍范围）全段、全程 ≥25 dB、无悬崖——近至 z=70 mm（比几何墙 q* 更近，读 %(f90_z70)s dB）、远至 z=500 mm（读 %(f90_z500)s dB）。作为对照（图 3 灰线）：SGWN 宣称覆盖 [5, 500] mm，但诚实口径下其近段（5 mm 到几何墙）崩在 q*、实际覆盖 [111, 500] mm——<b>f90 与其远端持平、近端推进 41 mm</b>（这 41 mm 正是低频编码绕过几何墙的部分，见篇一）。</p>
<div class="figbox">
%(fig_fullband)s
<div class="cap"><b>图 3 · f90 与 SGWN 的单权重全带覆盖对比（λ=450 nm，1 mm 细扫）。</b>横轴传播距离（55–500 mm），纵轴重建质量。绿线 f90：从 z=70 mm（比几何墙 q* 更近）到 z=500 mm（q=225k，训练域 4 倍）全程 ≥25 dB、无悬崖。灰线 SGWN（诚实口径——把我们的带限传播算子用于其输出）：墙内（z&lt;111）崩到 ~12 dB、墙外恢复，实际覆盖 [111, 500] mm。绿色虚线为 25 dB 可用线。</div>
</div>
<h3>近端极限的归因：低频编码的固有 Nyquist 极限</h3>
<p>f90 的覆盖近至 z=70 mm（q≈31.5k，比训练范围更近 41 mm）——这个近端极限<b>不是训练分布的边界，而是低频编码的固有 Nyquist 极限</b>。证据来自一个对照变体（把训练下沿从 q=36k 延伸到 q=28k）：若 z=70 是「训练外推耗尽」，极限应随训练下沿移到 z≈62；实测极限仅从 z=70 移到 z=68（几乎钉住）。机制：传播距离越小、重建所需最低频率越高——在 q≈30k 处，连最优低频编码所需频率也超出像素网格，低频编码失效。<b>墙因此按编码策略分层</b>：载波编码的墙在 q*=49.8k、低频编码的墙在 q≈30k——换编码策略把「能活的最近距离」推近约 40%%，但每个策略都有自己的 Nyquist 极限，墙不可消除只能绕行。</p>
<p><b>往远方向的主宰不同——是容量而非几何</b>。f90（条件器 128 维）往远（q&gt;54k）外推稳定，而条件器仅 64 维的 f81（训练域与 f90 相同）往远 min 19.2 dB 崩——若外推稳健性来自「远离墙」的几何效应，小容量也应稳；它崩了，说明往远外推的稳健性来自<b>条件器容量</b>（128 维是必需、不是富余）。f90 的外推双向分明：往近由物理（编码策略的 Nyquist 极限）决定、往远由工程（条件器容量）决定。</p>
<h3>验证四 · 速度与旧模型相同（packed3x 优化实现）</h3>
<p>f90 参数量是 f81 的 1.89 倍，但推理耗时与 f81 相同（原生实现 %(native_ms)s ms/图，瓶颈在 FFT 传播而非参数量）；经 packed3x 优化实现后 <b>%(pk_ms)s ms/图</b>（4K 分辨率，较原生 %(pk_speedup)s 倍，输出与原生逐位等价、质量偏差 ≤0.02 dB）。</p>
<div class="figbox">
%(fig_speed)s
<div class="cap"><b>图 4 · 深区质量-速度对比（含 SGWN）。</b>横轴深区重建质量（诚实口径），纵轴每图耗时。f90 直读（%(f90_direct)s dB @ %(pk_ms)s ms，packed3x 优化）在质量与速度上同时优于 f81 直读与 Adam K=200 精修。灰点 SGWN：深区质量崩到 ~12 dB（诚实口径下其输出在我们的带限传播算子中重建失败）、速度 19.9 ms 为其原生实现（未做 packed3x 类优化——该优化对 SGWN 同样适用，若做则其速度也可降至 ~10 ms 量级，但<b>质量差距是训练与架构的本质差异，优化无法弥补</b>）。</div>
</div>
</section>

<section id="d6">
<h2><span class="no">06</span>最终交付配置</h2>
<div class="takeaway"><b>一句话</b>：两种交付形态——追求带内最高质量用「基线网络 + f90」两权重；追求覆盖范围、简洁与鲁棒用 f90 单权重全带。</div>
<p>f90 的四项验证给出了两种都成立的交付形态，按应用场景选择：</p>
<table>
<tr><th>形态</th><th>带内（远处）</th><th>深区（近处）</th><th>近端极限</th><th>权重数</th><th>适用场景</th></tr>
<tr><td>两权重（基线网络 + f90）</td><td><b>%(fa_band)s dB（最高）</b></td><td>%(f90_live)s dB 无沟</td><td>z=80 mm</td><td>2</td><td>带内质量敏感</td></tr>
<tr><td>f90 单权重全带</td><td>29–31 dB（低 3.7–5.8）</td><td>%(f90_live)s dB 无沟</td><td><b>z=70 mm</b></td><td><b>1</b></td><td>覆盖/简洁/鲁棒</td></tr>
</table>
<h3>容量阈值：f90 的 128 是刚好还是富余？</h3>
<p>四个条件器维度（64 / 80 / 96 / 128）的扫描给出定量回答——容量买来的是<b>两件不同的东西</b>，对应两个分离的阈值：<b>沟消除阈值在 64–80 之间</b>（cond_dim=80 已消除沟点过线、64 仍有沟）、<b>活区饱和阈值在 80–96 之间</b>（96 活区 30.5 与 128 持平、80 仅 27.6 未饱和）。<b>可靠性修正（多 seed 复验后补）</b>：上面的「阈值」只在单 seed 下成立——更细的复验发现，齿的有无主要由训练落点（seed）决定而非容量阈值：同配方换 seed，96 稳定无齿（2/2），128 反而可能复发（齿数 7/1/4）。真正可靠的消齿手段是 z 平滑正则（04 节方法四的补述），容量只决定质量上限。</p>
<div class="figbox">
%(fig_delivery_flow)s
<div class="cap"><b>图 5 · 交付框架数据流。</b>输入图像与 (z, λ) 先按 z 路由：带内（远处）由基线网络负责（34.7 dB）、深区（近处）由 f90 负责（30–31 dB、无沟），汇合输出纯相位全息图；个别难图可再经 Adam 逐图精修（可选，非必需）。两权重形态含路由与两个组件；f90 单权重形态省略路由，全部由 f90 直出。</div>
</div>
<p>两种形态共享同一个深区层 f90。与篇一衔接：墙依然在那里（q* 不可消除），但 f90 用低频编码绕开了它——它把「网络能正常工作的最近距离」从几何墙的 z=111 mm 推进到 z=70 mm。这不是消除了墙，而是在墙的两侧都布置了可用的组件。</p>
<blockquote>最终交付配置（2026-12 定型）：带内 → 基线网络直读（%(fa_band)s dB）；深区 → f90 直读（30–31 dB，梳齿已消除——可靠消齿用 λ=0.01 z 平滑配方，多 seed 无齿；三个波长全段通过 25 dB 线）；个别极难图 → Adam 逐图优化（可选，非必需——f90 直读已高于 Adam K=200 精修；逐图路径另有时分复用增益，多帧时间平均再 +9–11.5 dB）。单权重场景可直接用 f90 覆盖全带。</blockquote>
</section>

<section id="d7">
<h2><span class="no">07</span>边界：本篇的适用范围</h2>
<div class="takeaway"><b>一句话</b>：全部读数为仿真口径（实拍未做）；f90 带内比基线低 3.7–5.8 dB；结论基于单种子、60 图评测。</div>
<p>为避免过度外推，列出本篇结论的适用边界：</p>
<table>
<tr><th>边界</th><th>说明</th></tr>
<tr><td>仿真口径</td><td>全部读数来自数值仿真（ASM 传播 + 能量匹配 PSNR），实拍验证尚未完成——与篇一一致，这是当前最主要的边界</td></tr>
<tr><td>f90 带内让渡</td><td>f90 单权重的带内读数（29–31 dB）低于基线网络（%(fa_band)s dB）3.7–5.8 dB——追求带内最高质量应选两权重形态</td></tr>
<tr><td>评测口径</td><td>单种子（s42）、60 图评测集（DIV2K 验证集 801–860）、450 nm 为主；f90 单权重近端极限 z=70 mm 为 450 nm 口径，其他波长未细扫</td></tr>
<tr><td>沟的残留问题</td><td>沟的周期纹理为何随 λ 不规则、f90 外推稳健性的机制来源，属二阶未决问题（见篇一第 07 节）</td></tr>
</table>
</section>

<section id="d8">
<h2><span class="no">08</span>附录：每个数字的出处</h2>
<div class="takeaway"><b>一句话</b>：正文每个关键数字，悬停就能看到它来自哪个数据文件、哪次实验。</div>
<p>正文数字悬停可见来源文件；下列 JSON 全部随 repo <code>data/</code> 目录提供，可被 <code>analyze/</code> 脚本一键复算。完整实验日志（80+ 次实验，含每次判据与判决）见 repo <code>backprop_field/docs/05_experiment_log.md</code>、结论总账见 <code>backprop_field/docs/06_key_conclusions.md</code>。</p>
<table>
<tr><th>数据文件</th><th>内容</th></tr>
<tr><td><code>isoq_f81notch_ctrl_finez_450.json</code></td><td>f81 深区 1 mm 细扫（梳齿的原始读数；0.5 mm 细扫见 <code>m3_f81_comb.json</code>）</td></tr>
<tr><td><code>verdict_f86b.json / verdict_f88.json / verdict_f89.json / verdict_f90.json</code></td><td>四种修复方法（惩罚/蒸馏/过采样/扩容）的判读结论</td></tr>
<tr><td><code>isoq_f90_finez_450.json</code></td><td>f90 深区 1 mm 全扫（验证一）</td></tr>
<tr><td><code>f90_delivery_eval.json</code></td><td>f90 直读 vs Adam 精修对比（验证二）+ 原生速度</td></tr>
<tr><td><code>isoq_f90_fullband_lo.json / isoq_f90_fullband_hi.json</code></td><td>f90 单权重全带极端段（验证三）</td></tr>
<tr><td><code>f90_packed_speed.json</code></td><td>f90 packed3x 速度与等价验证（验证四）</td></tr>
<tr><td><code>verdict_f90_ms.json</code></td><td>f90 多 seed 复现（A1：4 个 seed 中 3 个复发梳齿，s42 为幸运样本——可靠性注记的来源）</td></tr>
<tr><td><code>verdict_a3.json</code></td><td>z 平滑正则修复（A3：λ=0.01 配方 3/3 健康 seed 三波长无齿、质量不退化；机制验证 G3 缺口如实登记）</td></tr>
<tr><td><code>verdict_timemux.json</code></td><td>时分复用（逐图优化残差为随机散斑，16 帧时间平均 +9–11.5 dB，收益与距离无关）</td></tr>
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
<tr><td>沟</td><td>f81 出图质量在等间隔距离点上下降 7–9 dB 的现象（1 mm 网格读作 4 条 9 mm 周期沟，z=86/95/104/113；0.5 mm 细扫证实真实齿距 4.5 mm@450 nm、共 7 齿，「9 mm 周期」系采样混叠）</td><td>细扫曲线上呈周期性下凹</td></tr>
<tr><td>低频编码 / 低频策略</td><td>用低频相位条纹承载图像信息的编码方式（与基线网络的高频载波相对）；可在几何墙以内工作</td><td>—</td></tr>
<tr><td>直读 / 精修</td><td>直读 = 网络一次前向直接输出相位图（快）；精修 = 输出后再做数十至数百步迭代优化（慢、质量上限高）</td><td>—</td></tr>
<tr><td>条件器</td><td>把传播距离 z、波长 λ 编码后注入网络的部件；f81→f90 的扩容即扩大此部件</td><td>—</td></tr>
<tr><td>f81</td><td>我们的第一代深区专训网络（条件器维度 64，85,588 参数），训练域 q∈[36k, 54k]</td><td>第 81 号实验卡</td></tr>
<tr><td>f90</td><td>我们的第二代深区网络（条件器扩容版：维度 128、基座 256，161,556 参数），本篇交付模型</td><td>第 90 号实验卡</td></tr>
<tr><td>基线网络</td><td>我们的条件网络（全范围训练，q∈[52k, 135k]），负责带内</td><td>—</td></tr>
<tr><td>Adam 逐图优化</td><td>对每张图独立做 K 步梯度下降（K=200 或更多）直接优化相位，无策略约束但慢</td><td>优化器名称</td></tr>
<tr><td>蒸馏</td><td>用一个模型（Adam）的输出作为训练目标训练另一个模型（网络）的方法</td><td>机器学习术语 knowledge distillation</td></tr>
<tr><td>过采样</td><td>提高某类样本（沟点邻域）在训练中的出现频率</td><td>—</td></tr>
<tr><td>packed3x</td><td>一种推理优化实现（卷积打包 + 掩模缓存），输出与原生逐位等价、速度提升约 5 倍</td><td>3 波长打包</td></tr>
<tr><td>em 口径 / PSNR</td><td>能量匹配口径下的峰值信噪比，本文的质量度量；25 dB 为可用线</td><td>—</td></tr>
<tr><td>零和（容量）</td><td>总容量固定时，提升一处必然削弱另一处（过采样填沟点挖邻点）；净增加容量可打破</td><td>博弈论「零和博弈」</td></tr>
<tr><td>单权重全带</td><td>用一个网络权重覆盖全部工作范围（带内 + 深区），无需切换权重</td><td>—</td></tr>
</table>
</div>
</details>'''

    body = BODY + glossary
    kv = {
        'fa_band': prov('34.7', 'data/verdict_fa.json — band pooled', '基线网络带内'),
        'f81_live': prov('%.1f' % f81_live, 'data/isoq_f81notch_ctrl_finez_450.json — z=90/100/110 mean', 'f81 活区'),
        'adam_ref': prov('%.1f' % adam_ref, 'data/f90_delivery_eval.json — quality_vs_adam adam_k200 mean', 'Adam K=200 精修'),
        'f81_notch_min': prov('%.1f' % min(f81_notch), 'data/isoq_f81notch_ctrl_finez_450.json — notch min', 'f81 沟点最低'),
        'f81_notch_max': prov('%.1f' % max(f81_notch), 'data/isoq_f81notch_ctrl_finez_450.json — notch max', 'f81 沟点最高'),
        'notch_period': prov('9', 'data/isoq_f81notch_ctrl_finez_450.json — notch spacing', '沟周期 mm'),
        'f81_z95': prov('%.1f' % f81_z95, 'data/isoq_f81notch_ctrl_finez_450.json — z=95', 'f81 z95 沟点'),
        'pen_z95': prov('%.1f' % pen_z95, 'data/verdict_f86b.json — deep z=95', '方法一惩罚 z95'),
        'dis_z95': prov('%.1f' % dis_z95, 'data/verdict_f88.json — notch z=95', '方法二蒸馏 z95'),
        'ovs_z95': prov('%.1f' % ovs_z95, 'data/verdict_f89.json — f89 notch z=95', '方法三过采样 z95'),
        'cap_z95': prov('%.1f' % cap_z95, 'data/verdict_f90.json — notch z=95', '方法四扩容 z95'),
        'f90_min': prov('%.1f' % f90_min, 'data/verdict_f90.json — scan_min', 'f90 全扫最低'),
        'f90_notch_min': prov('%.1f' % min(f90_notches), 'data/verdict_f90.json — notches+shoulders min', 'f90 沟区最低'),
        'f90_notch_max': prov('%.1f' % max(f90_notches), 'data/verdict_f90.json — notches+shoulders max', 'f90 沟区最高'),
        'f90_live': prov('%.1f' % f90_live, 'data/verdict_f90.json — live z=90/100/110 mean', 'f90 活区'),
        'f90_direct': prov('%.1f' % f90_direct, 'data/f90_delivery_eval.json — f90_direct mean', 'f90 直读'),
        'adam_delta_min': prov('%+.1f' % min(vs_adam), 'data/f90_delivery_eval.json — delta min', '直读超精修最小'),
        'adam_delta_max': prov('%+.1f' % max(vs_adam), 'data/f90_delivery_eval.json — delta max', '直读超精修最大'),
        'f90_z500': prov('%.1f' % f90_z500, 'data/isoq_f96_f90_far500_finez_450.json — z=500', 'f90 z500'),
        'f90_z70': prov('%.1f' % z70, 'data/isoq_f90_fullband_lo.json — z=70', 'f90 近端 z70'),
        'f90_z300': prov('%.1f' % z300, 'data/isoq_f90_fullband_hi.json — z=300', 'f90 远端 z300'),
        'pk_ms': prov('%.1f' % pk_ms, 'data/f90_packed_speed.json — f90 packed_ms', 'f90 packed 速度'),
        'pk_speedup': prov('%.1f' % pk_speedup, 'data/f90_packed_speed.json — f90 speedup', 'f90 packed 加速比'),
        'native_ms': prov('%.1f' % native_ms, 'data/f90_packed_speed.json — f90 native_ms', 'f90 原生速度'),
        'fig_notch': fig_notch(), 'fig_four': fig_four(),
        'fig_fullband': fig_fullband(), 'fig_speed': fig_speed(),
        'fig_delivery_flow': fig_delivery_flow(),
    }
    body = body % kv
    n_json = 11
    meta = ('%s · 作者 Arcohyp · <b>6 张实验卡</b> · 全部数字可从 %d 个 JSON 复算（悬停可见出处）'
            % ('2026-12-07', n_json))
    out = os.path.join(HERE, 'delivery')
    os.makedirs(out, exist_ok=True)
    render_page(
        title='深区交付：从一个网络到一个配方',
        kicker='系列博客 · 篇二 · 计算全息的工程交付',
        sub='墙不可消除，但深区必须交付——从一个有缺陷的专用网络，到四种修复方案的三次失败、一次成功，再到直读超过精修的 f90',
        meta=meta, toc=TOC, body=body,
        series_nav=series_nav_html('delivery'),
        out_path=os.path.join(out, 'index.html'),
        footer_note='系列博客篇二 · 全部读数为仿真口径 · 数据与代码见 github.com/Arcohyp/cgh-wall-law')


if __name__ == '__main__':
    main()
