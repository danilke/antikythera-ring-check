"""Draws figures/section3_split.svg (and .png if rsvg-convert is installed): radial residuals of Section 3 fitted as
one rigid arc, and the gain in -2lnL from letting the holes from h onwards move as a separate piece.
Run simulate.py first: the reference lines come from results/simulation_results.json."""
import sys, os, json, shutil, subprocess
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from simulate import SECS, TRUTH, errorsN

ROOT=os.path.join(HERE,".."); sim=json.load(open(os.path.join(ROOT,"results","simulation_results.json")))
gains={int(k):v for k,v in sim["real_gains"].items()}; S=sim["summary"]
F,N,r,sr,st,p,sgn=TRUTH; er,_=errorsN(p,SECS,sgn)
idx=np.concatenate([i for _,i,_ in SECS]); sec=np.concatenate([[k[0]]*len(i) for k,i,_ in SECS])
m=sec==3; holes=idx[m].astype(int); res=er[m]*1000   # micrometres

INK,MUTED,GRID,BLUE,SURF="#191919","#666666","#e4e4e4","#257de0","#ffffff"
W,H=920,640; L,R=76,36; X0,X1=32.5,69.5
x=lambda h: L+(h-X0)/(X1-X0)*(W-L-R)
T1,B1=112,318; Y1=100.0
y1=lambda v: (T1+B1)/2-v/Y1*(B1-T1)/2
T2,B2=396,566; Y2=45.0
y2=lambda v: B2-v/Y2*(B2-T2)
o=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">',
   f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
   f'<text x="{L}" y="36" font-size="19" font-weight="bold" fill="{INK}">Section 3 of the calendar ring does not fit as one rigid arc</text>',
   f'<text x="{L}" y="58" font-size="13" fill="{MUTED}">Antikythera mechanism, Fragment C, holes 33–69. Data: Thoeni, Budiselic &amp; Ramsey (2019). Model: Woan &amp; Bayley (2024).</text>']
def panel_title(y,a,b): o.append(f'<text x="{L}" y="{y}" font-size="14" font-weight="bold" fill="{INK}">{a}<tspan dx="10" font-weight="normal" font-size="13" fill="{MUTED}">{b}</tspan></text>')
# ---- panel 1: residuals
panel_title(T1-16,"Radial residual, µm",f"published model, Section 3 as one arc (σr = {sr*1000:.0f} µm)")
for v in (-100,-50,0,50,100):
    o.append(f'<line x1="{L}" x2="{W-R}" y1="{y1(v):.1f}" y2="{y1(v):.1f}" stroke="{INK if v==0 else GRID}" stroke-width="1"/>')
    o.append(f'<text x="{L-10}" y="{y1(v)+4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{v:+d}</text>'.replace("+0","0"))
for h,v in zip(holes,res):
    o.append(f'<line x1="{x(h):.1f}" x2="{x(h):.1f}" y1="{y1(0):.1f}" y2="{y1(v):.1f}" stroke="{BLUE}" stroke-width="1.5"/>')
    o.append(f'<circle cx="{x(h):.1f}" cy="{y1(v):.1f}" r="4.5" fill="{BLUE}" stroke="{SURF}" stroke-width="1.5"><title>hole {h}: {v:+.0f} µm</title></circle>')
# ---- panel 2: gain by split position
panel_title(T2-16,"Improvement in −2 ln L","if the holes from h onwards may shift and rotate as a separate piece (3 extra parameters)")
for v in (0,10,20,30,40):
    o.append(f'<line x1="{L}" x2="{W-R}" y1="{y2(v):.1f}" y2="{y2(v):.1f}" stroke="{INK if v==0 else GRID}" stroke-width="1"/>')
    o.append(f'<text x="{L-10}" y="{y2(v)+4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{v}</text>')
bw=(x(1)-x(0))*1.5
for h,g in gains.items():
    xc=x(h-0.5); top=y2(g); rr=min(4,(B2-top)/2)
    o.append(f'<path d="M{xc-bw/2:.1f},{B2} V{top+rr:.1f} Q{xc-bw/2:.1f},{top:.1f} {xc-bw/2+rr:.1f},{top:.1f} H{xc+bw/2-rr:.1f} Q{xc+bw/2:.1f},{top:.1f} {xc+bw/2:.1f},{top+rr:.1f} V{B2} Z" fill="{BLUE}"><title>split before hole {h}: {g:.1f}</title></path>')
hb=sim["summary"]["real_split"]
o.append(f'<text x="{x(hb-0.5):.1f}" y="{y2(gains[hb])-7:.1f}" font-size="13" font-weight="bold" text-anchor="middle" fill="{INK}">{gains[hb]:.1f}</text>')
for v,lab in ((S["sim_max"],f'largest gain among {S["runs"]} simulated rigid rings'),(S["sim_p99"],"99th percentile of the simulated rings")):
    o.append(f'<line x1="{L}" x2="{W-R}" y1="{y2(v):.1f}" y2="{y2(v):.1f}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    o.append(f'<text x="{L+8}" y="{y2(v)-6:.1f}" font-size="12" fill="{MUTED}">{lab}: {v:.1f}</text>')
# ---- shared x axis and the split marker
xs=x(hb-0.5)
o.append(f'<line x1="{xs:.1f}" x2="{xs:.1f}" y1="{T1-2}" y2="{B1+4}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="3 3"/>')
o.append(f'<text x="{xs-8:.1f}" y="{T1+12}" font-size="12" text-anchor="end" fill="{INK}">radial crack in the adjacent outer band,</text>')
o.append(f'<text x="{xs-8:.1f}" y="{T1+27}" font-size="12" text-anchor="end" fill="{INK}">above holes {hb-1}–{hb} in the X-ray composite</text>')
for B in (B1,B2):
    for h in range(35,70,5):
        o.append(f'<line x1="{x(h):.1f}" x2="{x(h):.1f}" y1="{B+ (2 if B==B1 else 0)}" y2="{B+6}" stroke="{MUTED}" stroke-width="1"/>')
        o.append(f'<text x="{x(h):.1f}" y="{B+21}" font-size="12" text-anchor="middle" fill="{MUTED}">{h}</text>')
o.append(f'<text x="{(L+W-R)/2:.1f}" y="{B1+40}" font-size="12" text-anchor="middle" fill="{MUTED}">hole number</text>')
o.append(f'<text x="{(L+W-R)/2:.1f}" y="{B2+40}" font-size="12" text-anchor="middle" fill="{MUTED}">position of the split (bar between holes h−1 and h)</text>')
o.append(f'<text x="{L}" y="{H-12}" font-size="11.5" fill="{MUTED}">Simulated rings: same geometry, Section 3 rigid, Gaussian errors with the fitted σr and σt; for each ring the best of the same {len(gains)} split positions is kept.</text>')
o.append("</svg>")
out=os.path.join(ROOT,"figures","section3_split.svg"); open(out,"w",encoding="utf-8").write("\n".join(o)); print("wrote",os.path.relpath(out,ROOT))
if shutil.which("rsvg-convert"):
    subprocess.run(["rsvg-convert","-z","2","-o",out[:-4]+".png",out],check=True); print("wrote",os.path.relpath(out[:-4]+".png",ROOT))
