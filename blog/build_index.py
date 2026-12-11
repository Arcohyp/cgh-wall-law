"""build_index.py -- 系列博客目录页（index.html）。
三篇入口 + 系列题眼 + 完整档案链接。
"""
import os
from blog_common import CSS

HERE = os.path.dirname(os.path.abspath(__file__))

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>计算全息系列博客 · cgh-wall-law</title>
<style>%(css)s
.toclist{display:flex;flex-direction:column;gap:18px;margin:34px 0;}
.tocitem{border:1px solid var(--line);border-radius:14px;padding:22px 26px;background:var(--card);text-decoration:none;color:var(--ink);display:block;}
.tocitem:hover{border-color:var(--accent);box-shadow:0 2px 8px rgba(29,78,216,.08);}
.tocitem .part{font-size:12.5px;letter-spacing:.25em;color:var(--accent);font-weight:700;margin-bottom:6px;}
.tocitem .t{font-size:21px;font-weight:800;margin-bottom:8px;}
.tocitem .d{font-size:14.5px;color:var(--mut);line-height:1.7;}
.tocitem .go{margin-top:10px;font-size:13.5px;color:var(--accent);font-weight:600;}
</style>
</head>
<body>
<div class="wrap">
<header class="hero">
<div class="kicker">计算全息 · 神经网络 · 系列博客</div>
<h1>全息网络的近处失效与深区交付</h1>
<p class="sub">一个「绕开障碍、顺手把障碍研究清楚」的完整记录——通过绕开那堵墙，我们发现它的本质，并得到了深区交付方案</p>
<div class="meta">Arcohyp · 全部读数为仿真口径 · 每个数字可悬停溯源至数据文件</div>
</header>

<div class="callout"><b>这个系列讲什么。</b>我们训练神经网络为一块纯相位芯片（SLM）计算全息相位图。它在远处工作良好，但图案一拿近，画质就在某个距离一步坠崖——我们称之为「墙」。这个系列记录三件事：<b>篇一</b>把这堵墙研究清楚（它在哪、是什么、为什么消除不了）；<b>篇二</b>绕开它把深区交付做出来（一个 161,556 参数、直读质量超过逐图精修的深区网络 f90）；<b>篇三</b>回答墙之内还能推多近（近场四道极限的身份辨析，与一个能提前算边界的谱预算模型）。</div>

<div class="toclist">
<a class="tocitem" href="wall/index.html">
<div class="part">篇一 · 墙篇（科学发现）</div>
<div class="t">全息网络的近处失效：一堵几何决定的墙</div>
<div class="d">墙的位置由一行公式给出（q = κ·N·p²，只取决于芯片几何）；机制是「高频载波编码撞上像素奈奎斯特极限」；它不可通过增加训练数据、训练预算或频谱惩罚来消除。含 55 个实测参考点的墙定律、第三方模型 SGWN 的同墙验证、四次机制修订。</div>
<div class="go">阅读篇一 →</div>
</a>
<a class="tocitem" href="delivery/index.html">
<div class="part">篇二 · 交付篇（工程成果）</div>
<div class="t">深区交付：从一个网络到一个配方</div>
<div class="d">墙不可消除，但深区必须交付。从第一版三层部署方案出发，发现专用网络的梳齿状失效（等间隔单点沟），尝试四种修复（惩罚/蒸馏/过采样三败，扩容一成），最终得到 f90：深区全点 30+ dB、直读超过 Adam 逐图精修、单权重覆盖全带、packed3x 9.8 ms/图。</div>
<div class="go">阅读篇二 →</div>
</a>
<a class="tocitem" href="nearfield/index.html">
<div class="part">篇三 · 近场篇（边界测量）</div>
<div class="t">近场的四道极限：全息图到底能放多近</div>
<div class="d">「能放多近」没有单一答案：载波墙（q≈49.8k，真墙）、前馈低频策略墙（q≈30k，预算极限）、掩模断点（q≈28k，口径陷阱）、逐图收敛地板（q≈2.8k–5.3k，随预算可推 6–11 倍）。含无自由参数的谱预算模型（给定目标谱提前算 25 dB 边界）与固定深度展开 GS 的负结果。</div>
<div class="go">阅读篇三 →</div>
</a>
</div>

<h2>完整档案</h2>
<p>本系列所有结论均可复算：实验代码、80+ 次实验的完整日志（含每次的预登记判据与判决）、全部数据 JSON，见 GitHub 仓库 <a href="https://github.com/Arcohyp/cgh-wall-law">Arcohyp/cgh-wall-law</a>。</p>
<table>
<tr><th>档案</th><th>位置</th></tr>
<tr><td>实验代码与复算脚本</td><td>repo <code>backprop_field/code/</code>、<code>analyze/</code></td></tr>
<tr><td>完整实验日志（80+ 次，含判据与判决）</td><td>repo <code>backprop_field/docs/05_experiment_log.md</code></td></tr>
<tr><td>结论总账（C49–C68）</td><td>repo <code>backprop_field/docs/06_key_conclusions.md</code></td></tr>
<tr><td>全部数据 JSON（博客数字的来源）</td><td>repo <code>blog/data/</code>、<code>backprop_field/data/</code></td></tr>
</table>

<footer>
计算全息系列博客 · 仿真口径 · <a href="https://github.com/Arcohyp/cgh-wall-law">github.com/Arcohyp/cgh-wall-law</a>
</footer>
</div>
</body>
</html>""" % {'css': CSS}

out = os.path.join(HERE, 'index.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(PAGE)
print('written %s (%d bytes)' % (out, len(PAGE)))
