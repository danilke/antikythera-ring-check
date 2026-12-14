"""Robustness checks: subsets of sections, test of the error model, random-walk alternative, curvature-only radius."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ring
from ring import *
data=load(); grid=np.arange(336,384.01,0.5)
def run(label, secs, **kw):
    prof=profile(secs,grid); s=summarize(prof); F=dict(zip(prof[:,0],prof[:,1]))
    n=sum(len(i) for _,i,_ in secs)
    print(f"{label:44s} n={n:2d}  N={s['best']:6.1f}  68%: {s['lo68']:.1f}-{s['hi68']:.1f}  95%: {s['lo95']:.1f}-{s['hi95']:.1f}  r={s['r']:.2f}  | 354:{F[354.0]-s['Fmin']:5.1f} 360:{F[360.0]-s['Fmin']:5.1f} 365:{F[365.0]-s['Fmin']:5.1f}")
    return s
print("== 1. Subsets of the data (last three numbers: how much worse -2lnL is for N = 354 / 360 / 365 than for the best N)")
run("all sections", sections(data))
run("trimmed (no fracture-adjacent holes)", sections(data,trim=True))
for d in (1,2,3,7):
    run(f"without section {d}", sections(data,drop=(d,)))
run("section 3 only", [s for s in sections(data) if s[0][0]==3])
run("section 1 only", [s for s in sections(data) if s[0][0]==1])
run("section 3 split in half (at hole 52)", sections(data,split={3:52}))
run("sections 1 and 3 both split in half", sections(data,split={3:52,1:13}))

print("\n== 2. Independent position errors, or errors that accumulate hole to hole?")
ds=[]; pairs=[]
bysec={}
for s,h,x,y in data: bysec.setdefault(s,[]).append((x,y))
for s,pts in bysec.items():
    pts=np.array(pts)
    if len(pts)<3: continue
    d=np.hypot(*np.diff(pts,axis=0).T); ds+=list(d); pairs+=list(zip(d[:-1],d[1:]))
ds=np.array(ds); pr=np.array(pairs)
rho=np.corrcoef(pr[:,0],pr[:,1])[0,1]
print(f"  inter-hole distances: {len(ds)}, mean {ds.mean():.4f} mm, sd {ds.std(ddof=1):.4f} mm")
print(f"  lag-1 correlation of neighbouring distances: {rho:.2f} ({len(pr)} pairs)   [independent position errors give -0.5, stepping off hole by hole gives 0]")
# permutation-free SE for rho under H0=0: ~1/sqrt(n)
print(f"  standard error of that estimate: about {1/math.sqrt(len(pr)):.2f}")

print("\n== 3. Alternative error model: tangential error accumulates from hole to hole (random walk)")
def fit_rw(N, secs, p0=None, sgn=None, sig=None):
    if p0 is None: p0,sgn=start(N,secs)
    p=p0.copy(); sr,ss=sig if sig else (0.05,0.15)
    cuts=np.cumsum([len(i) for _,i,_ in secs])[:-1]
    n=sum(len(i) for _,i,_ in secs); m=n-len(secs)
    def parts(q):
        er,et=errors(q,N,secs,sgn)
        dt=np.concatenate([np.diff(a) for a in np.split(et,cuts)])
        return er,dt
    for _ in range(40):
        def res(q):
            er,dt=parts(q); return np.concatenate([er/sr,dt/ss])
        p=lm(res,p); er,dt=parts(p)
        nsr,nss=math.sqrt((er@er)/n), math.sqrt((dt@dt)/m)
        done=abs(nsr-sr)<1e-7 and abs(nss-ss)<1e-7; sr,ss=nsr,nss
        if done: break
    return n*math.log(sr*sr)+m*math.log(ss*ss), p, sr, ss, sgn
ring_fit=ring.fit
ring.fit=fit_rw
try:
    import importlib
    globals()['fit']=fit_rw
    def profile_rw(secs,grid):
        out=[]; base=fit_rw(355.0,secs)
        for direction in (grid[grid>=355.0], grid[grid<355.0][::-1]):
            p,sig,sgn=base[1],(base[2],base[3]),base[4]
            for N in direction:
                F,p,sr,ss,sgn=fit_rw(N,secs,p,sgn,sig); sig=(sr,ss); out.append((N,F,p[0],sr,ss))
        out.sort(); return np.array(out)
    for label,secs in (("all sections",sections(data)),("trimmed (no fracture-adjacent holes)",sections(data,trim=True)),("section 3 split in half (at hole 52)",sections(data,split={3:52}))):
        prof=profile_rw(secs,grid); s=summarize(prof); F=dict(zip(prof[:,0],prof[:,1]))
        print(f"  {label:30s} N={s['best']:6.1f}  68%: {s['lo68']:.1f}-{s['hi68']:.1f}  95%: {s['lo95']:.1f}-{s['hi95']:.1f}  r={s['r']:.2f}  step sd {s['st']:.3f} mm | 354:{F[354.0]-s['Fmin']:5.1f} 360:{F[360.0]-s['Fmin']:5.1f} 365:{F[365.0]-s['Fmin']:5.1f}")
finally:
    ring.fit=ring_fit

print("\n== 4. Curvature only (no spacing information): which radius do the arcs allow?")
def fit_r(secs):
    # common radius, own centre per section: minimise sum (|d-c_j|-r)^2 ; profile over r
    def cost(r):
        tot=0; n=0
        for _,_,xy in secs:
            if len(xy)<3: continue
            cx,cy,_=circle_fit(xy); c=np.array([cx,cy])
            f=lambda q: np.hypot(xy[:,0]-q[0],xy[:,1]-q[1])-r
            # start centre on the correct side at distance r
            m=xy.mean(0); u=(c-m)/np.linalg.norm(c-m); q=lm(f, m+u*r)
            e=f(q); tot+=e@e; n+=len(xy)
        return tot,n
    rs=np.arange(70,90.01,0.1); C=np.array([cost(r)[0] for r in rs]); n=cost(77)[1]
    F=n*np.log(C/n); k=F.argmin(); w=np.exp(-0.5*(F-F[k])); w/=w.sum(); c=np.cumsum(w)
    q=lambda x: float(np.interp(x,c,rs))
    return rs[k], q(.16), q(.84), q(.025), q(.975), math.sqrt(C[k]/n)
rb,l68,h68,l95,h95,sr=fit_r(sections(data))
print(f"  r = {rb:.1f} mm, 68%: {l68:.1f}-{h68:.1f}, 95%: {l95:.1f}-{h95:.1f}; radial scatter {sr:.3f} mm")
dbar=ds.mean()
for name,r in (("best",rb),("lower 95% bound",l95),("upper 95% bound",h95)):
    print(f"  {name}: r={r:.1f} -> N = 2*pi*r/spacing = {2*math.pi/(2*math.asin(dbar/(2*r))):.1f}")
print(f"  with a mean spacing of {dbar:.3f} mm, 365 holes need r = {365*dbar/(2*math.pi):.1f} mm; 360 need {360*dbar/(2*math.pi):.1f} mm; 354 need {354*dbar/(2*math.pi):.1f} mm")
