"""Antikythera calendar ring: how many holes in the full circle?
Data: Thoeni, Budiselic, Ramsey (2019), Harvard Dataverse doi:10.7910/DVN/VJGLVS (CC0), local copy in ../data.
Model: Woan & Bayley (2024), arXiv:2403.00040 - sections of one circle (radius r, N equally spaced holes),
each section shifted/rotated on its own; Gaussian radial and tangential errors.
This is a profile likelihood (maximised over all nuisance parameters), not the full Bayesian marginalisation of the paper."""
import csv, math, pathlib
import numpy as np
DATA=pathlib.Path(__file__).resolve().parent.parent/"data"/"hole_measurements.csv"

def load():
    with open(DATA, encoding="utf-8", newline="") as f:
        rows=list(csv.DictReader(f))
    return [(int(r["Section ID"]), int(r["Hole"]), float(r["Mean(X)"]), float(r["Mean(Y)"])) for r in rows]

def sections(data, min_holes=2, trim=False, split=None, drop=()):
    """-> list of (label, idx array, xy array). split={sec: hole number where a new piece starts}"""
    groups={}
    for s,h,x,y in data:
        if s in drop: continue
        key=(s,0)
        if split and s in split and h>=split[s]: key=(s,1)
        groups.setdefault(key,[]).append((h,x,y))
    out=[]
    for key,pts in sorted(groups.items()):
        if trim: pts=pts[1:-1]
        if len(pts)>=min_holes:
            a=np.array(pts); out.append((key, a[:,0], a[:,1:3]))
    return out

def circle_fit(xy):
    A=np.c_[2*xy[:,0],2*xy[:,1],np.ones(len(xy))]; b=(xy**2).sum(1)
    cx,cy,c=np.linalg.lstsq(A,b,rcond=None)[0]
    return cx,cy,math.sqrt(c+cx*cx+cy*cy)

def errors(p, N, secs, sgn):
    """radial and tangential errors (mm) for all holes"""
    r=p[0]; er=[]; et=[]
    for j,(_,idx,xy) in enumerate(secs):
        x0,y0,al=p[1+3*j:4+3*j]
        phi=sgn*2*np.pi*(idx-1)/N+al
        c,s=np.cos(phi),np.sin(phi)
        ex=r*c-(xy[:,0]-x0); ey=r*s-(xy[:,1]-y0)
        er.append(ex*c+ey*s); et.append(-ex*s+ey*c)
    return np.concatenate(er), np.concatenate(et)

def lm(fun, p, iters=60):
    lam=1e-3; f=fun(p); cost=f@f
    for _ in range(iters):
        J=np.empty((len(f),len(p)))
        for k in range(len(p)):
            h=1e-6*max(1.0,abs(p[k])); q=p.copy(); q[k]+=h; J[:,k]=(fun(q)-f)/h
        A=J.T@J; g=J.T@f
        for _ in range(12):
            try: step=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-12), -g)
            except np.linalg.LinAlgError: lam*=10; continue
            q=p+step; fq=fun(q); cq=fq@fq
            if cq<cost:
                improved=(cost-cq)/max(cost,1e-300); p,f,cost=q,fq,cq; lam=max(lam/5,1e-9); break
            lam*=5
        else: break
        if improved<1e-13: break
    return p

def start(N, secs):
    allxy=np.vstack([xy for _,_,xy in secs]); allidx=np.concatenate([i for _,i,_ in secs])
    cx,cy,r=circle_fit(allxy)
    ang=np.unwrap(np.arctan2(allxy[:,1]-cy, allxy[:,0]-cx))
    sgn=1.0 if np.polyfit(allidx,ang,1)[0]>0 else -1.0
    p=[r]
    for _,idx,xy in secs:
        a=np.arctan2(xy[:,1]-cy, xy[:,0]-cx)-sgn*2*np.pi*(idx-1)/N
        p+= [cx,cy,math.atan2(np.sin(a).mean(),np.cos(a).mean())]
    return np.array(p), sgn

def fit(N, secs, p0=None, sgn=None, sig=None):
    """max likelihood over r, section shifts/rotations and the two error sizes.
    returns (-2 ln L up to a constant, params, sigma_r, sigma_t)"""
    if p0 is None: p0,sgn=start(N,secs)
    p=p0.copy(); sr,st=sig if sig else (0.05,0.15)
    n=sum(len(i) for _,i,_ in secs)
    for _ in range(40):
        def res(q):
            er,et=errors(q,N,secs,sgn); return np.concatenate([er/sr,et/st])
        p=lm(res,p)
        er,et=errors(p,N,secs,sgn)
        nsr,nst=math.sqrt((er@er)/n), math.sqrt((et@et)/n)
        done=abs(nsr-sr)<1e-7 and abs(nst-st)<1e-7
        sr,st=nsr,nst
        if done: break
    return n*math.log(sr*sr)+n*math.log(st*st), p, sr, st, sgn

def profile(secs, grid):
    out=[]; p=None; sgn=None; sig=None
    N0=355.0; base=fit(N0,secs)                       # good starting point in the middle
    for direction in (grid[grid>=N0], grid[grid<N0][::-1]):
        p,sig,sgn=base[1],(base[2],base[3]),base[4]
        for N in direction:
            F,p,sr,st,sgn=fit(N,secs,p,sgn,sig); sig=(sr,st); out.append((N,F,p[0],sr,st))
    out.sort(); return np.array(out)

def summarize(prof):
    N,F=prof[:,0],prof[:,1]; k=F.argmin(); d=F-F[k]
    w=np.exp(-0.5*d); w/=w.sum(); c=np.cumsum(w)
    q=lambda x: float(np.interp(x,c,N))
    return dict(best=N[k], r=prof[k,2], sr=prof[k,3], st=prof[k,4], med=q(.5), lo68=q(.16), hi68=q(.84), lo95=q(.025), hi95=q(.975), Fmin=F[k])

if __name__=="__main__":
    data=load(); print("holes in the table:",len(data),"; sections:",len(set(d[0] for d in data)))
    grid=np.arange(338,380.01,0.25)
    for label,secs in (("All data",sections(data)),("Trimmed (first and last hole of each section removed)",sections(data,trim=True))):
        print(f"\n{label}: holes per section",{k[0]:len(i) for k,i,_ in secs},"total",sum(len(i) for _,i,_ in secs))
        prof=profile(secs,grid); s=summarize(prof)
        print(f"  best N = {s['best']:.2f}; median {s['med']:.2f}, 68%: {s['lo68']:.2f}-{s['hi68']:.2f}, 95%: {s['lo95']:.2f}-{s['hi95']:.2f}")
        print(f"  radius r = {s['r']:.2f} mm; sigma_r = {s['sr']:.3f} mm, sigma_t = {s['st']:.3f} mm")
        F=dict(zip(prof[:,0],prof[:,1]))
        for n in (354,355,360,365):
            print(f"  N={n}: -2lnL worse than the best value by {F[float(n)]-s['Fmin']:.1f}")
