"""Look-elsewhere simulation: how much does splitting Section 3 improve the fit when the arc is really rigid?
N is fitted as a free parameter here (faster than profiling over a grid).
usage: simulate.py [runs] [workers]"""
import sys, os, math, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ring import load, sections, start, lm
SPLITS=list(range(38,66,2))

def errorsN(p, secs, sgn):
    N=p[0]; r=p[1]; er=[]; et=[]
    for j,(_,idx,xy) in enumerate(secs):
        x0,y0,al=p[2+3*j:5+3*j]
        phi=sgn*2*np.pi*(idx-1)/N+al; c,s=np.cos(phi),np.sin(phi)
        ex=r*c-(xy[:,0]-x0); ey=r*s-(xy[:,1]-y0)
        er.append(ex*c+ey*s); et.append(-ex*s+ey*c)
    return np.concatenate(er), np.concatenate(et)

def fit_free(secs, N0=355.0):
    """max likelihood with N free. returns (-2lnL up to const, N, r, sr, st, params, sgn)"""
    p0,sgn=start(N0,secs); p=np.concatenate([[N0],p0]); sr,st=0.03,0.12
    n=sum(len(i) for _,i,_ in secs)
    for _ in range(30):
        def res(q):
            er,et=errorsN(q,secs,sgn); return np.concatenate([er/sr,et/st])
        p=lm(res,p,iters=40); er,et=errorsN(p,secs,sgn)
        nsr,nst=math.sqrt((er@er)/n), math.sqrt((et@et)/n)
        done=abs(nsr-sr)<1e-6 and abs(nst-st)<1e-6; sr,st=nsr,nst
        if done: break
    return n*math.log(sr*sr)+n*math.log(st*st), p[0], p[1], sr, st, p, sgn

def best_gain(data):
    base=fit_free(sections(data))
    gains={h: base[0]-fit_free(sections(data,split={3:h}),N0=base[1])[0] for h in SPLITS}
    h=max(gains,key=gains.get)
    return base, gains, h

def synth(seed, truth, secs):
    rng=np.random.default_rng(seed); F,N,r,sr,st,p,sgn=truth; out=[]
    for j,(key,ix,xy) in enumerate(secs):
        x0,y0,al=p[2+3*j:5+3*j]; phi=sgn*2*np.pi*(ix-1)/N+al
        a=rng.normal(0,sr,len(ix)); b=rng.normal(0,st,len(ix))
        out+=[(key[0],int(i),float(x0+(r+u)*np.cos(f)-v*np.sin(f)),float(y0+(r+u)*np.sin(f)+v*np.cos(f))) for i,u,v,f in zip(ix,a,b,phi)]
    return out

def one(seed):
    base,gains,h=best_gain(synth(seed,TRUTH,SECS))
    return (seed, base[1], h, gains[h], gains[60])

DATA=load(); SECS=sections(DATA); TRUTH=fit_free(SECS)

if __name__=="__main__":
    runs=int(sys.argv[1]) if len(sys.argv)>1 else 20
    workers=int(sys.argv[2]) if len(sys.argv)>2 else 1
    t=time.time(); base,gains,h=best_gain(DATA)
    print(f"real data: N={base[1]:.2f} r={base[2]:.2f} sigma_r={base[3]:.4f} sigma_t={base[4]:.4f}")
    print("  gain in -2lnL by split position (new piece starts at hole h):", {k:round(v,1) for k,v in gains.items()})
    print(f"  best split: before hole {h}, gain {gains[h]:.1f}")
    print(f"simulating {runs} rings with a rigid Section 3 (same geometry, Gaussian errors with the fitted sigmas); for each, the best gain over the same {len(SPLITS)} split positions")
    t=time.time()
    if workers>1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool: res=pool.map(one, range(1,runs+1), chunksize=5)
    else: res=[one(s) for s in range(1,runs+1)]
    g=np.array([r[3] for r in res]); Ns=np.array([r[1] for r in res])
    out=dict(runs=runs, real_gain=float(gains[h]), real_split=h, sim_mean=float(g.mean()), sim_p95=float(np.percentile(g,95)), sim_p99=float(np.percentile(g,99)), sim_max=float(g.max()), exceed=int((g>=gains[h]).sum()), N_mean=float(Ns.mean()), N_sd=float(Ns.std()), seconds=round(time.time()-t,1))
    print(json.dumps(out,indent=1))
    json.dump(dict(summary=out, real_gains=gains, runs=res), open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results","simulation_results.json"),"w"))
