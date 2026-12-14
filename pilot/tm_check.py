"""Independent TM-polarisation check of the topology example. NumPy.
Earth H_y satisfies div(rho grad H_y)=i omega mu H_y, Dirichlet top.
Half-widths and depths in km. Symmetric normal-incidence excitation.
"""
from functools import lru_cache
from pathlib import Path
import csv
import time
import connectivity as te
import mt2d_pair as base
import numpy as np

# profile "D" has a central gap, "C" a connection
@lru_cache(8)
def matrices(L,n,lo,hi):
    k,_,_ = base.geometry(L,n,6.)
    def weights(w):
        j = np.arange(n)
        f = w/L
        sinprod = f*(np.sinc(f*(j[:,None]-j))-np.sinc(f*(j[:,None]+j)))
        return base.geometry(L,n,w)[1],sinprod
    m,q = weights(hi)
    m0,q0 = weights(lo)
    R = 300*np.eye(n) - 299*(m-m0)
    K = np.outer(k,k)*(300*np.eye(n) - 299*(q-q0))
    # Precompute inverse Cholesky for symmetrised generalised eigensystem
    W = np.linalg.inv(np.linalg.cholesky(R))
    return R, W, W@K@W.T, W@W.T


def one(T,L,n,profiles=te.PROFILES,parts=te.PARTS):
    k,_,phi = base.geometry(L,n,6.)
    a = 2j*np.pi*base.MU*1e6/T
    p = np.sqrt(k*k+a/100.)
    bottom = 300*np.sqrt(k*k+a/300.)
    d = np.exp(-10*p)
    top = 100*p
    out,modes = {},{}
    for key,layers in profiles.items():
        Y=None
        for label,width in reversed(layers):
            if label not in modes:
                R,W,K,I = matrices(L,n,*parts[label])
                v,U = np.linalg.eig(K+a*I)
                S = np.sqrt(v)
                V = W.T@U
                Q = (R@V)*S
                modes[label]=V,Q,S
            V,Q,S=modes[label]
            e=np.exp(-width*S)
            B=bottom[:,None]*V if Y is None else Y@V
            refl=np.linalg.solve(Q+B,(Q-B)*e)
            H=V+(V*e)@refl
            flux=Q-(Q*e)@refl
            Y=np.linalg.solve(H.T,flux.T).T
        Yd=Y*(1-d*d)+np.diag(top*(1+d*d))
        rhs = -Y[:,0]*d[0]
        rhs[0] += top[0]*d[0]
        up = np.linalg.solve(Yd,rhs)
        q = -2*top*d*up
        q[0] += top[0]
        z = phi@q/1000
        out[key]=np.column_stack((np.log(abs(z)**2/(abs(a)*1e-6)),np.angle(z,deg=True)))
    return out


def checks():
    from mt_pair import forward
    variants={"layered":(("all",5.),),"split":(("D",3.),("D",2.)),"open":te.PROFILES["open"],
              "background":(("none",5.),)}
    parts={**te.PARTS,"all":(0.,48.),"none":(0.,0.)}
    for t in [.01,1.,3.16227766,10.]:
        u=one(t,48,64,variants,parts)
        assert np.max(abs(u["layered"]-np.array(forward(t,1.))))<1e-7
        assert np.max(abs(u["open"]-u["split"]))<1e-7
        assert np.max(abs(u["background"]-np.array(forward(t,300.))))<1e-7
    print("passed 1D, background and split-interface checks")


def main():
    start=time.perf_counter()
    checks()
    rows=[]
    # All 17 frequencies. Half-domain is in km.
    for L,n in [(48,96),(48,192),(48,384),(96,384),(96,576),(144,576)]:
        y = [one(T,L,n) for T in base.PERIODS]
        z = np.array([[a[name] for a in y] for name in te.PROFILES])/base.SCALES
        assert np.max(abs(z-z[:,:,::-1]))<1e-7
        for cut in [13,15,17]:
            for noise in ["iid","both"]:
                mask = np.arange(len(base.PERIODS))[:,None] < cut
                mask = np.broadcast_to(mask,z.shape[1:3])
                w = base.whiten(z,mask,noise)
                for r in te.metrics(w):
                    rows.append(dict(L=L,n=n,Tmax=base.PERIODS[cut-1],noise=noise,**r))
                    if noise=="iid" and cut==17:
                        print("TM",L,n,r["bridge"],round(r["d"],5),round(r["error_min"],5),
                              "time",round(time.perf_counter()-start,2),flush=True)
        with Path(__file__).with_suffix(".csv").open("w",encoding="utf-8",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
