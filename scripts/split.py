"""Section 3 (holes 33-69): one rigid arc, or two pieces?
1. radial residuals of the published model (Section 3 as one arc)
2. the fitted offset if holes 60-69 are allowed to move as a separate piece
3. what that does to N"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ring import load, sections, fit, errors, profile, summarize

data=load(); secs=sections(data); N0=355.25
F,p,sr,st,sgn=fit(N0,secs)
er,et=errors(p,N0,secs,sgn)
idx=np.concatenate([i for _,i,_ in secs]); sec=np.concatenate([[k[0]]*len(i) for k,i,_ in secs])
print(f"== 1. Section 3 as one rigid arc (N={N0}): sigma_r = {sr:.3f} mm. Radial residuals by hole, in units of sigma_r:")
m=sec==3
line=[f"{int(h)}:{e/sr:+.1f}" for h,e in zip(idx[m],er[m])]
for k in range(0,len(line),10): print("  "+"  ".join(line[k:k+10]))
a=er[m][idx[m]<60]; b=er[m][idx[m]>=60]
print(f"  mean before hole 60: {a.mean()*1000:+.0f} um (n={len(a)}); from hole 60 on: {b.mean()*1000:+.0f} um (n={len(b)})")

s2=sections(data,split={3:60}); N2=357.0; F2,p2,sr2,st2,sgn2=fit(N2,s2)
lab=[k for k,_,_ in s2]; j1=lab.index((3,0)); j2=lab.index((3,1))
c1=p2[1+3*j1:4+3*j1]; c2=p2[1+3*j2:4+3*j2]
print(f"\n== 2. Holes 60-69 as a separate piece (N={N2}): sigma_r = {sr2:.3f} mm, sigma_t = {st2:.3f} mm")
print(f"  arc-centre of the second piece is displaced by ({c2[0]-c1[0]:+.2f}, {c2[1]-c1[1]:+.2f}) mm and rotated by {math.degrees(c2[2]-c1[2]):+.2f} deg")
print("  for scale, fitted arc-centres of all sections (mm):")
for j,k in enumerate(lab):
    print(f"    section {k[0]}{'b' if k[1] else ' '}: ({p2[1+3*j]:.2f}, {p2[2+3*j]:.2f})  alpha = {math.degrees(p2[3+3*j]):.2f} deg")

print("\n== 3. Effect on N (profile likelihood; last column: -2lnL worse than the best N)")
grid=np.arange(340,376.01,0.25)
for label,ss in (("Section 3 as one arc (as published)",sections(data)),
                 ("Section 3 split before hole 60",sections(data,split={3:60})),
                 ("same, trimmed (ends of every piece removed)",sections(data,split={3:60},trim=True)),
                 ("holes 60-69 dropped",sections([d for d in data if not (d[0]==3 and d[1]>=60)]))):
    prof=profile(ss,grid); s=summarize(prof); Fd=dict(zip(prof[:,0],prof[:,1]))
    rel="  ".join(f"{n}: {Fd[float(n)]-s['Fmin']:.1f}" for n in (354,355,360,365))
    print(f"  {label:44s} N={s['best']:.2f}  68%: {s['lo68']:.1f}-{s['hi68']:.1f}  95%: {s['lo95']:.1f}-{s['hi95']:.1f}  r={s['r']:.2f}  sigma_r={s['sr']:.3f} | {rel}")
