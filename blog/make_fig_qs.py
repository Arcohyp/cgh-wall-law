#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_fig_qs.py — 十一波长扫描（blog/data/lambdascan_merged_11lam.json）两种可视化：

  1) assets/fig_qs_heatmap.svg  λ–z 俯视热图（博客「图 1b」，build_blog.py 读取后内联）
  2) qs3d.html                  轻量三维交互页（原生 canvas、零依赖、数据内联）

家规 4：墙带数字不手写——由池化曲线 knee 检测程序化复算，算法与服务器
qcond_wall_avoidance/analyze/fig_q_surface_tier1.py 对齐（SMOOTH_WIN=21，
阈值 −0.5 / −3.0 dB）；复算锚点与服务器 3D 图 fig_q_surface_11lam 的
wall band 读数一致（wlo=56,547 / whi=72,540，断言把关）。
"""
import json, os, math, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')

d = json.load(open(os.path.join(D, 'lambdascan_merged_11lam.json'), encoding='utf-8'))
LAM, ZS = d['lambdas_nm'], d['z_list']
TW = {wl: d['bands'][str(wl)]['two_w'] for wl in LAM}

# ============================================================
# 墙带：池化曲线 knee 检测（与服务器 fig_q_surface_tier1.py 同算法）
# ============================================================
pool = sorted((wl * z, p) for wl, arr in TW.items() for z, p in zip(ZS, arr))
qa = [p[0] for p in pool]
pa = [p[1] for p in pool]
span = (qa[-1] - qa[0]) / len(qa)
SMOOTH_WIN = 21

def smooth_q(q):
    idx = [i for i, a in enumerate(qa) if abs(a - q) <= span * SMOOTH_WIN * 0.5]
    if len(idx) < 5:
        idx = sorted(range(len(qa)), key=lambda i: abs(qa[i] - q))[:5]
    return statistics.median([pa[i] for i in idx])

plateau = statistics.median(pa[:len(pa) // 10])
f_s = [smooth_q(q) for q in qa]
wlo = qa[next(i for i, v in enumerate(f_s) if v < plateau - 0.5)]
whi = qa[next(i for i, v in enumerate(f_s) if v < plateau - 3.0)]
# 复算锚点：服务器 fig_q_surface_11lam.html 的 wall band（3D 图判读注记）
assert abs(wlo - 56547) < 300, 'wlo 复算偏离: %d' % round(wlo)
assert abs(whi - 72540) < 400, 'whi 复算偏离: %d' % round(whi)

# ============================================================
# 1. 热图 assets/fig_qs_heatmap.svg（λ–z 俯视，550 实测格）
# ============================================================
VIRIDIS = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]

def vir(t):
    t = min(max(t, 0.0), 1.0)
    u = t * (len(VIRIDIS) - 1)
    i = min(int(u), len(VIRIDIS) - 2)
    f_ = u - i
    a, b = VIRIDIS[i], VIRIDIS[i + 1]
    return 'rgb(%d,%d,%d)' % tuple(int(round(a[k] + (b[k] - a[k]) * f_)) for k in range(3))

LO, HI = 35.5, 43.5
W, H = 680, 368
ML, MR, MT, MB = 54, 66, 34, 44
PW, PH = W - ML - MR, H - MT - MB
NZ = len(ZS)
CH = PH / NZ                                   # 50 行
lam_edge_lo = LAM[0] - (LAM[1] - LAM[0]) / 2.0
lam_edge_hi = LAM[-1] + (LAM[-1] - LAM[-2]) / 2.0
col_edges = [lam_edge_lo] + [(LAM[i] + LAM[i + 1]) / 2.0 for i in range(len(LAM) - 1)] + [lam_edge_hi]

def X(wl):
    return ML + (wl - lam_edge_lo) / (lam_edge_hi - lam_edge_lo) * PW

def zy(z):
    """z 值 → 行中心像素（索引连续映射，行中心对齐）"""
    if z <= ZS[0]:
        idx = 0.0
    elif z >= ZS[-1]:
        idx = float(NZ - 1)
    else:
        j = max(i for i in range(NZ - 1) if ZS[i] <= z)
        idx = j + (z - ZS[j]) / (ZS[j + 1] - ZS[j])
    return MT + PH - (idx + 0.5) * CH

s = ['<svg viewBox="0 0 %d %d" class="chart" role="img" aria-label="十一波长 λ–z 质量面热图">' % (W, H)]
s.append('<defs><linearGradient id="vg11" x1="0" y1="1" x2="0" y2="0">')
for t in (0.0, 0.25, 0.5, 0.75, 1.0):
    s.append('<stop offset="%.2f" stop-color="%s"/>' % (t, vir(t)))
s.append('</linearGradient></defs>')

n_cells = 0
for i, wl in enumerate(LAM):
    x0, x1 = X(col_edges[i]), X(col_edges[i + 1])
    for j, z in enumerate(ZS):
        v = TW[wl][j]
        y0 = MT + PH - (j + 1) * CH
        s.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.2f" fill="%s">'
                 '<title>λ=%d nm · z=%g mm · %.2f dB</title></rect>'
                 % (x0, y0, x1 - x0, CH + 0.5, vir((v - LO) / (HI - LO)), wl, z, v))
        n_cells += 1

# λ 刻度（列中心）
for i, wl in enumerate(LAM):
    cx = X((col_edges[i] + col_edges[i + 1]) / 2.0)
    s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#9ca3af" stroke-width="1"/>' % (cx, MT + PH, cx, MT + PH + 4))
    s.append('<text x="%.1f" y="%d" class="tick" text-anchor="middle">%d</text>' % (cx, MT + PH + 16, wl))
# z 刻度
for zt in (85, 100, 115, 130, 150):
    yy = zy(zt)
    s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#9ca3af" stroke-width="1"/>' % (ML - 4, yy, ML, yy))
    s.append('<text x="%d" y="%.1f" class="tick" text-anchor="end">%d</text>' % (ML - 7, yy + 4, zt))
yc = MT + PH / 2
s.append('<text x="%d" y="%d" class="axislab" text-anchor="middle">λ (nm)</text>' % (ML + PW // 2, H - 2))
s.append('<text x="11" y="%.0f" class="axislab" text-anchor="start" transform="rotate(-90 11 %.0f)">z (mm)</text>' % (yc, yc))

# 色标条
bx = ML + PW + 8
s.append('<rect x="%d" y="%d" width="13" height="%d" fill="url(#vg11)" stroke="#e5e7eb" stroke-width="0.8"/>' % (bx, MT, PH))
for vt in range(36, 44):
    yy = MT + (HI - vt) / (HI - LO) * PH
    s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#9ca3af" stroke-width="1"/>' % (bx + 13, yy, bx + 17, yy))
    s.append('<text x="%d" y="%.1f" class="tick" text-anchor="start">%d</text>' % (bx + 20, yy + 4, vt))
s.append('<text x="%d" y="%d" class="tick" text-anchor="middle">dB</text>' % (bx + 6, MT - 8))

# 慢坡带（双描：白底虚线 + 黑虚线，任何底色上可读）
def wall_poly(q, n=24):
    la = max(LAM[0], q / ZS[-1])
    lb = min(LAM[-1], q / ZS[0])
    if la >= lb:
        return None
    pts = []
    for k in range(n + 1):
        wl_ = la + (lb - la) * k / n
        pts.append((X(wl_), zy(q / wl_)))
    return pts

label_anchors = []
for q, txt in ((wlo, '慢坡带下沿 q≈%.1fk' % (wlo / 1000)),
               (whi, '慢坡带上沿 q≈%.1fk' % (whi / 1000))):
    pts = wall_poly(q)
    p1, p2 = pts[0], pts[-1]
    pl = ' '.join('%.1f,%.1f' % p for p in pts)
    s.append('<polyline points="%s" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-dasharray="9 6" opacity="0.85"/>' % pl)
    s.append('<polyline points="%s" fill="none" stroke="#111827" stroke-width="1.4" stroke-dasharray="5 4"/>' % pl)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    lx, ly = mx + dy / L * 11, my - dx / L * 11
    ang = math.degrees(math.atan2(dy, dx))
    s.append('<text x="%.1f" y="%.1f" transform="rotate(%.1f %.1f %.1f)" class="tick" text-anchor="middle" '
             'style="fill:#111827;paint-order:stroke;stroke:#ffffff;stroke-width:3px;stroke-linejoin:round;font-weight:650">%s</text>'
             % (lx, ly, ang, lx, ly, txt))
    label_anchors.append((lx, ly))

s.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#9ca3af" stroke-width="1"/>' % (ML, MT, PW, PH))
s.append('</svg>')
svg_heat = ''.join(s)

# ---- 热图自检 ----
assert n_cells == 550, n_cells
assert svg_heat.count('<rect') == n_cells + 2, 'rect 数不符（含色标条+边框）'
assert svg_heat.count('<title>') == 550
vals = [v for arr in TW.values() for v in arr]
assert LO <= min(vals) and max(vals) <= HI, '值域越界'
for q in (wlo, whi):
    for px, py in wall_poly(q):
        assert ML - 1 <= px <= ML + PW + 1 and MT - 1 <= py <= MT + PH + 1, (q, px, py)
a1, a2 = label_anchors
assert math.hypot(a1[0] - a2[0], a1[1] - a2[1]) > 40, '两条墙带标签锚点过近'
assert len(svg_heat) < 160000, 'SVG 超重'
for la in label_anchors:
    assert 0 <= la[0] <= W and 0 <= la[1] <= H, '标签越界'

with open(os.path.join(HERE, 'assets', 'fig_qs_heatmap.svg'), 'w', encoding='utf-8') as f:
    f.write(svg_heat)

# ============================================================
# 2. qs3d.html 轻量三维交互页（原生 canvas，数据内联）
# ============================================================
NL, NZG = 12, 18
lam_g = [round(LAM[0] + (LAM[-1] - LAM[0]) * k / (NL - 1), 1) for k in range(NL)]
z_g = [round(ZS[0] + (ZS[-1] - ZS[0]) * k / (NZG - 1), 1) for k in range(NZG)]
wire = [[wl_, round(smooth_q(wl_ * z_), 2), z_] for wl_ in lam_g for z_ in z_g]
walls3d = []
for q in (wlo, whi):
    la = max(LAM[0], q / 150.0)
    lb = min(LAM[-1], q / 85.0)
    fq = round(smooth_q(q), 2)
    walls3d.append([[round(la + (lb - la) * k / 24.0, 1), fq, round(q / (la + (lb - la) * k / 24.0), 1)]
                    for k in range(25)])
bands_json = [[wl, [round(v, 2) for v in TW[wl]]] for wl in LAM]

# 投影镜像自检（与页面 JS 逐式一致）→ 默认视角初始缩放 S0
A0, B0, YS = -0.70, 0.42, 2.5
CX_, CY_, CZ_ = 545.0, 39.0, 117.5

def projm(x, y, z):
    x -= CX_
    y = (y - CY_) * YS
    z -= CZ_
    ca, sa, cb, sb = math.cos(A0), math.sin(A0), math.cos(B0), math.sin(B0)
    x1 = x * ca + z * sa
    z1 = -x * sa + z * ca
    return abs(x1), abs(y * cb - z1 * sb)

bxm = bym = 0.0
pts_all = ([[wl, v, z] for wl in LAM for v, z in zip(TW[wl], ZS)] +
           [[x, y, z] for x in (440, 650) for y in (34, 44) for z in (80, 155)])
for p in pts_all:
    a_, b_ = projm(*p)
    bxm = max(bxm, a_)
    bym = max(bym, b_)
S0 = round(min(400.0 / bxm, 250.0 / bym), 2)
assert 1.5 < S0 < 12, S0

TPL = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三维视图 · 十一波长质量面 · cgh-wall-law</title>
<style>
 body{margin:0;font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;color:#1f2937;background:#fafaf9;}
 .wrap{max-width:960px;margin:0 auto;padding:24px 20px 64px;}
 h1{font-size:21px;margin:12px 0 4px;font-weight:750;}
 .sub{font-size:14px;color:#6b7280;margin:0 0 14px;}
 .bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:0 0 12px;}
 button{font:inherit;font-size:13px;padding:5px 14px;border:1px solid #e5e7eb;background:#fff;border-radius:8px;cursor:pointer;}
 button:hover{border-color:#1d4ed8;color:#1d4ed8;}
 .hint{font-size:12.5px;color:#6b7280;}
 #cv{display:block;width:100%;height:auto;background:#fff;border:1px solid #e5e7eb;border-radius:12px;cursor:grab;touch-action:none;}
 #cv:active{cursor:grabbing;}
 #readout{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:13px;color:#1d4ed8;min-height:19px;margin:10px 0 0;}
 .back{font-size:13px;color:#6b7280;}
 .back a{color:#1d4ed8;text-decoration:none;}
 .note{font-size:13px;color:#6b7280;line-height:1.75;margin-top:16px;border-top:1px dashed #e5e7eb;padding-top:12px;}
 .note code{font-family:ui-monospace,Consolas,monospace;font-size:.9em;background:#f3f4f6;border-radius:5px;padding:1px 6px;}
</style>
</head>
<body>
<div class="wrap">
<div class="back"><a href="index.html">&larr; 返回博客</a></div>
<h1>十一波长质量面 · 三维</h1>
<p class="sub">x = λ（450–638 nm），z = 传播距离（85–150 mm），高度 = em-PSNR（垂直轴 2.5× 夸张显示）。11 条实测带（每条 50 实测点）+ f(λ·z) 参考面线框 + 慢坡带。</p>
<div class="bar">
  <button id="b0">默认视角</button>
  <button id="b1">俯视（λ–z）</button>
  <button id="b2">侧视（z–dB）</button>
  <span class="hint">拖动旋转 · 滚轮缩放 · 悬停读数 · 双击复位</span>
</div>
<canvas id="cv"></canvas>
<div id="readout"> </div>
<p class="note">数据与博客图 1b 同源：<code>data/lambdascan_merged_11lam.json</code>——11 λ × 50 z = {{NPTS}} 个实测点（two_w 交付口径：双权重逐点选优 + 每图 20 步 Adam 精修，100 图，无插值）。
慢坡带由池化曲线 knee 检测程序化复算：下沿 q≈{{WLO}}、上沿 q≈{{WHI}} nm·mm（黑虚线骑在参考面上，高度 = 该 q 处的池化中值）。
本页零依赖（原生 canvas），数据内联，整页约 {{KB}} KB。生成脚本：<code>blog/make_fig_qs.py</code>。</p>
</div>
<script>
"use strict";
const ZS={{ZS}},BANDS={{BANDS}},WIREF={{WIREF}},WALL={{WALL}},NL={{NL}},NZG={{NZG}},S0={{S0}},YS=2.5;
const XR=[440,650],YR=[34,44],ZR=[80,155];
const CX=(XR[0]+XR[1])/2,CY=(YR[0]+YR[1])/2,CZ=(ZR[0]+ZR[1])/2;
const VIEWS=[[-0.70,0.42],[0,-Math.PI/2],[Math.PI/2,0]];
let A=VIEWS[0][0],B=VIEWS[0][1],S=S0;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d"),ro=document.getElementById("readout");
const DPR=Math.min(window.devicePixelRatio||1,2);
const CW=920,CHH=580;
cv.width=CW*DPR;cv.height=CHH*DPR;
function P(p){
  const x=p[0]-CX,y=(p[1]-CY)*YS,z=p[2]-CZ;
  const ca=Math.cos(A),sa=Math.sin(A),cb=Math.cos(B),sb=Math.sin(B);
  const x1=x*ca+z*sa,z1=-x*sa+z*ca,y2=y*cb-z1*cb*0+0,z2=y*sb+z1*cb;
  return [CW/2+x1*S,CHH/2-(y*cb-z1*sb)*S,z2];
}
function bandColor(wl){
  const t=(wl-450)/(638-450);
  return "hsl("+(220-t*225).toFixed(0)+",72%,52%)";
}
function line3(pts){
  ctx.beginPath();
  for(let i=0;i<pts.length;i++){const q=P(pts[i]);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]);}
  ctx.stroke();
}
let hoverCache=[];
function draw(){
  ctx.setTransform(DPR,0,0,DPR,0,0);
  ctx.lineJoin="round";
  ctx.clearRect(0,0,CW,CHH);
  hoverCache=[];
  ctx.font="11px system-ui,sans-serif";
  // ---- 坐标轴（角点出发三条边）----
  const o=[XR[0],YR[0],ZR[0]];
  ctx.strokeStyle="#9ca3af";ctx.lineWidth=1.2;ctx.setLineDash([]);
  line3([o,[XR[1],YR[0],ZR[0]]]);line3([o,[XR[0],YR[1],ZR[0]]]);line3([o,[XR[0],YR[0],ZR[1]]]);
  ctx.fillStyle="#6b7280";
  const tick=(p,txt)=>{const q=P(p);ctx.fillText(txt,q[0]+6,q[1]-5);};
  [450,500,550,600].forEach(w=>tick([w,YR[0],ZR[0]],""+w));
  [36,38,40,42,44].forEach(v=>tick([XR[0],v,ZR[0]],""+v));
  [100,125,150].forEach(z=>tick([XR[0],YR[0],z],""+z));
  const e1=P([XR[1],YR[0],ZR[0]]),e2=P([XR[0],YR[1],ZR[0]]),e3=P([XR[0],YR[0],ZR[1]]);
  ctx.font="12px system-ui,sans-serif";
  ctx.fillText("λ (nm)",e1[0]-30,e1[1]+16);
  ctx.fillText("dB",e2[0]-14,e2[1]-8);
  ctx.fillText("z (mm)",e3[0]+8,e3[1]+16);
  // ---- 参考面线框（f(λz) 池化滑动中值）----
  ctx.strokeStyle="#cbd5e1";ctx.lineWidth=1;ctx.globalAlpha=0.9;
  for(let i=0;i<NL;i++){const pts=[];for(let j=0;j<NZG;j++)pts.push(WIREF[i*NZG+j]);line3(pts);}
  for(let j=0;j<NZG;j++){const pts=[];for(let i=0;i<NL;i++)pts.push(WIREF[i*NZG+j]);line3(pts);}
  ctx.globalAlpha=1;
  // ---- 慢坡带（黑虚线骑在参考面上）----
  const QV=[{{WLOV}},{{WHIV}}];
  ctx.strokeStyle="#111827";ctx.lineWidth=1.6;ctx.setLineDash([7,5]);
  WALL.forEach((w,k)=>{
    line3(w);
    const q=P(w[Math.floor(w.length/2)]);
    const txt="q≈"+(QV[k]/1000).toFixed(1)+"k";
    ctx.setLineDash([]);
    ctx.font="11.5px system-ui,sans-serif";
    ctx.lineWidth=3;ctx.strokeStyle="#ffffff";ctx.strokeText(txt,q[0]-26,q[1]-8);
    ctx.lineWidth=1;ctx.fillStyle="#111827";ctx.fillText(txt,q[0]-26,q[1]-8);
    ctx.setLineDash([7,5]);ctx.strokeStyle="#111827";ctx.lineWidth=1.6;
  });
  ctx.setLineDash([]);
  // ---- 11 实测带（深度排序，远→近）----
  const bands=BANDS.map(b=>{
    const pts=b[1].map((v,j)=>[b[0],v,ZS[j]]);
    let dz=0;pts.forEach(p=>{dz+=P(p)[2];});
    return {wl:b[0],pts,depth:dz/pts.length};
  }).sort((a,b)=>b.depth-a.depth);
  for(const b of bands){
    const col=bandColor(b.wl);
    ctx.strokeStyle=col;ctx.lineWidth=2;line3(b.pts);
    ctx.fillStyle=col;
    for(const p of b.pts){
      const q=P(p);
      ctx.beginPath();ctx.arc(q[0],q[1],2.2,0,6.2832);ctx.fill();
      hoverCache.push({x:q[0],y:q[1],wl:b.wl,z:p[2],v:p[1]});
    }
    const q0=P(b.pts[0]);
    ctx.font="10.5px system-ui,sans-serif";
    ctx.fillStyle=col;ctx.fillText(""+b.wl,q0[0]+7,q0[1]+3);
    ctx.font="11px system-ui,sans-serif";
  }
}
draw();
// ---- 交互 ----
let drag=null;
cv.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY};cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointerup",()=>{drag=null;});
cv.addEventListener("pointermove",e=>{
  const r=cv.getBoundingClientRect();
  if(drag){
    const dx=(e.clientX-drag.x)*CW/r.width,dy=(e.clientY-drag.y)*CHH/r.height;
    A+=dx*0.008;
    B=Math.max(-1.45,Math.min(1.45,B+dy*0.008));
    drag={x:e.clientX,y:e.clientY};
    draw();ro.textContent=" ";
  }else{
    const mx=(e.clientX-r.left)*CW/r.width,my=(e.clientY-r.top)*CHH/r.height;
    let best=null,bd=121;
    for(const c of hoverCache){
      const dd=(c.x-mx)*(c.x-mx)+(c.y-my)*(c.y-my);
      if(dd<bd){bd=dd;best=c;}
    }
    ro.textContent=best?("λ="+best.wl+" nm · z="+best.z+" mm · "+best.v.toFixed(2)+" dB"):" ";
  }
});
cv.addEventListener("wheel",e=>{
  e.preventDefault();
  S=Math.max(S0*0.35,Math.min(S0*4,S*(e.deltaY<0?1.12:0.89)));
  draw();
},{passive:false});
cv.addEventListener("dblclick",()=>{A=VIEWS[0][0];B=VIEWS[0][1];S=S0;draw();});
document.getElementById("b0").onclick=()=>{A=VIEWS[0][0];B=VIEWS[0][1];S=S0;draw();};
document.getElementById("b1").onclick=()=>{A=VIEWS[1][0];B=VIEWS[1][1];S=S0;draw();};
document.getElementById("b2").onclick=()=>{A=VIEWS[2][0];B=VIEWS[2][1];S=S0;draw();};
</script>
</body>
</html>
'''

def _js(o):
    return json.dumps(o, separators=(',', ':'))

npts = len(LAM) * len(ZS)
html3d = (TPL.replace('{{ZS}}', _js(ZS))
             .replace('{{BANDS}}', _js(bands_json))
             .replace('{{WIREF}}', _js(wire))
             .replace('{{WALL}}', _js(walls3d))
             .replace('{{NL}}', str(NL)).replace('{{NZG}}', str(NZG))
             .replace('{{S0}}', str(S0))
             .replace('{{WLOV}}', str(int(round(wlo))))
             .replace('{{WHIV}}', str(int(round(whi))))
             .replace('{{WLO}}', '%.1fk' % (wlo / 1000))
             .replace('{{WHI}}', '%.1fk' % (whi / 1000))
             .replace('{{NPTS}}', str(npts)))
kb = (len(html3d.encode('utf-8')) + 1023) // 1024
html3d = html3d.replace('{{KB}}', str(kb))
assert '{{' not in html3d, '模板占位符未替换干净'
assert len(bands_json) == 11 and all(len(b[1]) == 50 for b in bands_json)
assert len(wire) == NL * NZG and len(walls3d) == 2 and len(walls3d[0]) == 25

with open(os.path.join(HERE, 'qs3d.html'), 'w', encoding='utf-8') as f:
    f.write(html3d)

print('written assets/fig_qs_heatmap.svg: %d bytes, %d cells' % (len(svg_heat), n_cells))
print('written qs3d.html: %d bytes (~%d KB), S0=%.2f' % (len(html3d), kb, S0))
print('wall band (recomputed): wlo=%d whi=%d (plateau=%.2f)' % (round(wlo), round(whi), plateau))
print('two_w range: %.2f .. %.2f' % (min(vals), max(vals)))
