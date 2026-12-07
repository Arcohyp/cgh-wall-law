"""blog_common.py -- shared library for the cgh-wall-law blog series.

Shared by build_wall.py (篇一《墙篇》) and build_delivery.py (篇二《交付篇》).
Provides: data loading, prov() source-anchoring, SVG chart helpers, CSS,
and the page render skeleton. Each blog builds its own BODY and calls
render_page().
"""
import json
import os
import html

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')


def load(name):
    with open(os.path.join(D, name), encoding='utf-8') as f:
        return json.load(f)


def prov(num, src, note=''):
    """Source-anchored number: hover shows the data file it recomputes from."""
    n = html.escape(note)
    return '<span class="prov" data-tip="%s">%s</span>' % (
        html.escape(src + ((' — ' + n) if n else '')), num)


def _line_chart(w, h, ml, mb, xr, yr, series, xticks, yticks, xlab, ylab,
                hline=None, vlines=None, fmt_pts=True, dot_r=2.6):
    """series: list of dict(pts=[(x,y)], color, dash, label, marker)."""
    def X(x): return ml + (x - xr[0]) / (xr[1] - xr[0]) * (w - ml - 14)
    def Y(y): return h - mb - (y - yr[0]) / (yr[1] - yr[0]) * (h - mb - 22)
    p = ['<svg viewBox="0 0 %d %d" class="chart" role="img">' % (w, h)]
    for yt in yticks:
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="grid"/>' % (ml, Y(yt), w - 14, Y(yt)))
        p.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%g</text>' % (ml - 6, Y(yt) + 4, yt))
    for xt in xticks:
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="grid"/>' % (X(xt), h - mb, X(xt), 18))
        p.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%g</text>' % (X(xt), h - mb + 16, xt))
    p.append('<text x="%d" y="%d" class="axislab" text-anchor="middle">%s</text>' % ((ml + w) // 2, h - 2, xlab))
    p.append('<text x="11" y="%d" class="axislab" text-anchor="start" transform="rotate(-90 11 %d)">%s</text>' % ((h - mb + 20) // 2, (h - mb + 20) // 2, ylab))
    if hline:
        hy = Y(hline[0])
        p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-dasharray="5 4" stroke-width="1.2"/>' % (ml, hy, w - 14, hy, hline[1]))
        p.append('<text x="%d" y="%.1f" class="tick" style="fill:%s">%s</text>' % (ml + 4, hy - 5, hline[1], hline[2]))
    for v in (vlines or []):
        p.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="%s" stroke-width="1.4" opacity="0.8"/>' % (X(v[0]), 18, X(v[0]), h - mb, v[1], v[2]))
        p.append('<text x="%.1f" y="30" class="tick" style="fill:%s" text-anchor="middle" opacity="0.9">%g</text>' % (X(v[0]), v[1], v[0]))
    for s in series:
        pts = s['pts']
        if len(pts) >= 2:
            dstr = ' '.join('%.1f,%.1f' % (X(x), Y(min(max(y, yr[0]), yr[1]))) for x, y in pts)
            dash = ' stroke-dasharray="%s"' % s['dash'] if s.get('dash') else ''
            p.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"%s opacity="%.2f"/>' % (dstr, s['color'], dash, s.get('op', 1.0)))
        if fmt_pts:
            for x, y in pts:
                if yr[0] <= y <= yr[1] and xr[0] <= x <= xr[1]:
                    p.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" opacity="%.2f"/>' % (X(x), Y(y), dot_r, s['color'], s.get('op', 1.0)))
    p.append('</svg>')
    return ''.join(p)


def legend(items):
    parts = ['<div class="legend">']
    for color, label, dash in items:
        dd = ' border-top-style: dashed;' if dash else ''
        parts.append('<span class="lg"><i style="background:%s;border-top-color:%s;%s"></i>%s</span>' % (color, color, dd, label))
    parts.append('</div>')
    return ''.join(parts)


CSS = """
:root{--ink:#1f2937;--mut:#6b7280;--line:#e5e7eb;--bg:#fafaf9;--card:#ffffff;--accent:#1d4ed8;--wall:#dc2626;}
*{box-sizing:border-box;}
body{margin:0;font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;color:var(--ink);background:var(--bg);line-height:1.85;font-size:16px;}
.wrap{max-width:880px;margin:0 auto;padding:0 24px 96px;}
.hero{padding:64px 0 36px;border-bottom:1px solid var(--line);margin-bottom:44px;}
.kicker{font-size:13px;letter-spacing:.35em;color:var(--mut);text-transform:uppercase;margin-bottom:14px;}
h1{font-size:32px;line-height:1.35;margin:0 0 14px;font-weight:800;}
.sub{font-size:17px;color:var(--mut);margin:0 0 20px;}
.meta{font-size:13.5px;color:var(--mut);}
.meta b{color:var(--ink);font-weight:600;}
h2{font-size:24px;margin:60px 0 8px;font-weight:750;}
h2 .no{color:var(--mut);font-weight:400;font-variant-numeric:tabular-nums;margin-right:10px;}
h3{font-size:18px;margin:30px 0 6px;}
p{margin:14px 0;}
.lead{font-size:18px;color:#374151;}
.figbox{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 18px 14px;margin:26px 0;box-shadow:0 1px 2px rgba(0,0,0,.03);}
.figbox .cap{font-size:13.5px;color:var(--mut);margin-top:10px;line-height:1.7;border-top:1px dashed var(--line);padding-top:10px;}
.figbox .cap b{color:var(--ink);}
.chart{width:100%;height:auto;display:block;background:#fff;}
.grid{stroke:#eef0f2;stroke-width:1;}
.tick{font-size:11px;fill:#6b7280;}
.axislab{font-size:12px;fill:#6b7280;}
.ann{font-size:11.5px;fill:#6b7280;}
.barlab{font-size:12.5px;fill:#374151;}
.barval{font-size:12.5px;fill:#1f2937;font-weight:650;}
.panels{display:flex;flex-wrap:wrap;gap:14px;justify-content:center;}
.panel{flex:1 1 300px;max-width:340px;margin:0;}
.panel figcaption{text-align:center;font-size:13px;color:var(--mut);margin-bottom:6px;font-weight:600;}
.legend{display:flex;flex-wrap:wrap;gap:14px;justify-content:center;margin-top:12px;font-size:13px;color:var(--mut);}
.legend .lg{display:inline-flex;align-items:center;gap:6px;}
.legend i{width:20px;height:0;border-top:3px solid;display:inline-block;}
table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px;background:var(--card);}
th,td{border:1px solid var(--line);padding:9px 12px;text-align:left;vertical-align:top;}
th{background:#f3f4f6;font-weight:650;font-size:13.5px;}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;}
tr.hl td{background:#fff7ed;}
.prov{border-bottom:1.5px dotted #9ca3af;cursor:help;position:relative;}
.prov:hover::after{content:attr(data-tip);position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);background:#111827;color:#fff;padding:7px 12px;border-radius:8px;font-size:12px;white-space:nowrap;z-index:9;line-height:1.5;}
.callout{border-left:4px solid var(--accent);background:#eff6ff;border-radius:0 10px 10px 0;padding:14px 20px;margin:22px 0;font-size:15px;}
.callout.red{border-color:var(--wall);background:#fef2f2;}
.takeaway{border-left:3px solid var(--accent);background:#f0f7ff;border-radius:0 8px 8px 0;padding:9px 16px;margin:8px 0 20px;font-size:14.5px;}
.takeaway b{color:var(--accent);font-weight:600;}
blockquote{border-left:3px solid var(--line);margin:18px 0;padding:4px 20px;color:#4b5563;}
code,.mono{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:.9em;background:#f3f4f6;border-radius:5px;padding:1px 6px;}
.formula{font-size:19px;text-align:center;margin:26px 0;font-family:Georgia,"Times New Roman",serif;}
.formula i{font-style:italic;}
footer{border-top:1px solid var(--line);margin-top:72px;padding-top:24px;font-size:13px;color:var(--mut);}
.toc{position:fixed;left:18px;top:120px;width:190px;font-size:13px;color:var(--mut);display:none;}
.toc a{color:var(--mut);text-decoration:none;display:block;padding:3px 0;}
.toc a:hover{color:var(--accent);}
@media(min-width:1280px){.toc{display:block;}}
.glossary{width:100%;border-collapse:collapse;font-size:14px;margin-top:8px;}
.glossary td{border:1px solid var(--line);padding:6px 10px;vertical-align:top;}
.glossary td:first-child{white-space:nowrap;font-weight:600;color:var(--ink);}
.glosssummary{cursor:pointer;color:var(--mut);font-size:14px;}
.glosssummary:hover{color:var(--accent);}
.badge{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 12px;color:var(--mut);margin-right:8px;}
.seriesnav{display:flex;gap:14px;flex-wrap:wrap;margin:22px 0;}
.seriesnav a{flex:1 1 240px;border:1px solid var(--line);border-radius:12px;padding:14px 18px;text-decoration:none;color:var(--ink);background:var(--card);}
.seriesnav a:hover{border-color:var(--accent);}
.seriesnav .t{font-weight:700;font-size:15px;}
.seriesnav .d{font-size:13px;color:var(--mut);margin-top:4px;}
.seriesnav .cur{border-color:var(--accent);background:#eff6ff;}
"""


def render_page(title, kicker, sub, meta, toc, body, series_nav, out_path,
                footer_note=''):
    toc_html = ''
    if toc:
        toc_html = ('<nav class="toc"><b>目录</b>' + ''.join(
            '<a href="#%s">%s</a>' % (i, t) for i, t in toc) + '</nav>')
    page = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s</title>
<style>%(css)s</style>
</head>
<body>
%(toc)s
<div class="wrap">
%(series_nav)s
<header class="hero">
<div class="kicker">%(kicker)s</div>
<h1>%(title)s</h1>
<p class="sub">%(sub)s</p>
<div class="meta">%(meta)s</div>
</header>
%(body)s
<footer>
%(footer)s
</footer>
</div>
</body>
</html>""" % {
        'title': title, 'css': CSS, 'toc': toc_html, 'series_nav': series_nav,
        'kicker': kicker, 'sub': sub, 'meta': meta, 'body': body,
        'footer': footer_note}
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(page)
    n_prov = page.count('class="prov"')
    print('written %s (%d bytes, %d prov)' % (out_path, len(page), n_prov))


def series_nav_html(current):
    """Two-part series navigation. current in {'wall', 'delivery'}."""
    items = [
        ('wall', '篇一 · 墙篇', '全息网络的近处失效：一堵几何决定的墙', 'index.html'),
        ('delivery', '篇二 · 交付篇', '深区交付：从一个网络到一个配方', 'delivery/index.html'),
    ]
    parts = ['<div class="seriesnav">']
    for key, t, d, href in items:
        cls = ' class="cur"' if key == current else ''
        href = href if current != 'delivery' or key != 'wall' else '../index.html'
        if current == 'delivery' and key == 'delivery':
            href = 'index.html'
        parts.append('<a href="%s"%s><div class="t">%s</div><div class="d">%s</div></a>' % (href, cls, t, d))
    parts.append('</div>')
    return ''.join(parts)
