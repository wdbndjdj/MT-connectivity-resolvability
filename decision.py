"""Analytic Gaussian benchmarks and finite-library worst-case bounds."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri
from design import models, periods, stations
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
label=np.array([m['label'] for m in models])
ids=np.array([m['id'] for m in models])
idx=np.arange(len(models))
main=idx[idx%49<16]
primary=idx[idx%49<37]
ALL={'pair':np.array([0,13]),'pilot':np.array([0,1,13]),
    'r1':main[:16],'r3':main[16:32],'r9':main[32:], 'core':main,
    'geometry':primary,'complete':idx}
def rows(name,records):
    with (DATA/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
@lru_cache(None)
def raw(mode,grid='fine'):
    file={'TE':'te_check','TM':'tm_fine'}[mode] if grid=='fine' else mode.lower()
    with np.load(DATA/(file+'.npz')) as a:
        assert np.array_equal(a['ids'],ids)
        y=a['y']
    assert y.shape==(len(ids),17,12,2)
    return y
@lru_cache(None)
def whiten(mode,cut=17,noise='iid',grid='fine'):
    if mode=='Joint':
        return np.hstack([whiten(k,cut,noise,grid) for k in ('TE','TM')])
    v=(raw(mode,grid)[:,:cut]/[.05,1.5]).reshape(len(ids),-1,2)
    if noise=='iid': return v.reshape(len(ids),-1)
    gamma=.25 if noise in ('shared','stress') else 0.
    tau=.20 if noise in ('static','stress') else 0.
    K=np.kron(np.eye(cut),(1-gamma)*np.eye(12)+gamma*np.ones((12,12)))
    B=(tau/.05)**2*np.kron(np.ones((cut,cut)),np.eye(12))
    return np.hstack([solve_triangular(np.linalg.cholesky(C),v[:,:,i].T,lower=True).T
                        for i,C in enumerate([K+B,K])])

def separator(a,b):
    """Wolfe minimum norm on b-a. A returned gap is always remeasured on the original sets.
    The shortest convex combination gives an upper bound on the best linear gap.
    """
    i,j=np.unravel_index(cdist(a,b).argmin(),(len(a),len(b)))
    pairs=[(i,j)]
    weights=np.ones(1)
    best=-np.inf
    best_w=None
    for _ in range(600):
        V=np.stack([b[j]-a[i] for i,j in pairs])
        p=weights@V
        n=np.linalg.norm(p)
        if n<1.e-11: break
        w=p/n
        i,j=np.argmax(a@w),np.argmin(b@w)
        gap=(b[j]-a[i])@w
        if gap>best:
            best=gap
            best_w=w
        if n-best<1.e-9 or (i,j) in pairs: break
        pairs.append((i,j))
        weights=np.r_[weights,0.]
        while len(pairs)>1:
            V=np.stack([b[j]-a[i] for i,j in pairs])
            q=np.linalg.lstsq((V[1:]-V[0]).T,-V[0],rcond=1.e-12)[0]
            q=np.r_[1.-q.sum(),q]
            if q.min()>=-1.e-13:
                weights=q.clip(0)/q.clip(0).sum()
                break
            neg=q<0.
            t=np.min(weights[neg]/(weights[neg]-q[neg]))
            weights=(1-t)*weights+t*q
            keep=weights>1.e-12
            pairs=[pair for pair,k in zip(pairs,keep) if k]
            weights=weights[keep]/weights[keep].sum()
    if best_w is None: return np.zeros(a.shape[1]),0.,n
    return best_w,best,n

def bounds(x,subset):
    a=subset[label[subset]==0]
    b=subset[label[subset]==1]
    d=cdist(x[a],x[b])
    i,j=np.unravel_index(d.argmin(),d.shape)
    D=d[i,j]
    w,gap,hi=separator(x[a],x[b])
    assert gap<=D+1.e-8 and gap<=hi+1.e-8
    z=ndtri(.95)
    return dict(n=len(subset),open_id=ids[a[i]],connected_id=ids[b[j]],D=D,
                lower=ndtr(-D/2),margin=gap,hull_hi=hi,linear_upper=ndtr(-max(0.,gap)/2),
                reject_lower=max(0.,ndtr(z-D)-.05),reject_upper=max(0.,ndtr(z-max(0.,gap))-.05))
def run():
    res=[]
    for grid,noise,cut in [('coarse','iid',17),('fine','iid',17),('fine','stress',17),
                           ('fine','iid',13),('fine','iid',15),('fine','iid',16),
                           ('fine','static',17),('fine','shared',17)]:
        for mode in ['TE','TM','Joint']:
            x=whiten(mode,cut,noise,grid)
            for k,s in ALL.items():
                D=bounds(x,s)
                res.append(dict(grid=grid,noise=noise,cut=cut,mode=mode,library=k,**D))
                if grid=='fine' and cut==17 and noise=='iid':
                    print(mode,k,D['open_id'],D['connected_id'],*[round(D[key],6) for key in ['D','margin','hull_hi','lower','linear_upper']])
    rows('bounds.csv',res)
    out=[]
    for mode in ['TE','TM','Joint']:
        x=whiten(mode)
        c=whiten(mode,17,'iid','coarse')
        for i in idx[label==0]:
            for j in idx[label==1]:
                d=np.linalg.norm(x[i]-x[j])
                out.append(dict(mode=mode,open_id=ids[i],connected_id=ids[j],D=d,error=ndtr(-d/2),
                          coarse=np.linalg.norm(c[i]-c[j]),drift=np.linalg.norm((x[i]-x[j])-(c[i]-c[j]))))
    rows('all_pairs.csv',out)
if __name__=='__main__':
    run()
