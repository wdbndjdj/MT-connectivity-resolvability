"""Selective joint inversion. Train and calibrate with coarse responses only.

Usage:
    python -B robust.py --calibrate
    python -B robust.py --evaluate
    python -B robust.py --observation obs.npy
No options runs calibration followed by evaluation. Test labels never enter predict().
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.spatial.distance import cdist
from scipy.stats import binom, ncx2
from scipy.optimize import brentq
from decision import DATA, ids, label, primary, idx, main, whiten, rows
ALPHA=.05
EPS=.10                         # radius in baseline whitened units
DELTA=.001                       # joint calibration failure budget
NCAL=65536
NTEST=16384
CAL_SEED=275021
TEST_SEED=610703
CATALOGS={'full':idx,'omit':primary}
CACHE=DATA/'robust_frozen.npz'
MAX_RESID=ncx2.ppf(.999,816,EPS**2)


def logsum(a):
    m=np.max(a,axis=1)
    return m+np.log(np.exp(a-m[:,None]).sum(axis=1))


def responses():
    return whiten('Joint',17,'iid','coarse')


def order():
    # k-th smallest under null, using exact binomial tails. A union bound
    # works even though null calibrations reuse Gaussian residuals.
    p=ndtr(ndtri(ALPHA-DELTA)-EPS)
    ntests=sum(len(s) for s in CATALOGS.values())
    k=int(binom.isf(DELTA/ntests,NCAL,1-p))+1
    tail=binom.sf(k-1,NCAL,1-p)
    assert ntests*tail<=DELTA and 1<=k<=NCAL
    return p,k,ntests*tail


def calibrate():
    p,k,failure=order()
    X=responses()
    # Calibration noise is identical across templates, not across replicates.
    # Use a separate span for each library. No withheld mean enters any
    # omitted-library threshold, including through the numerical QR basis.
    M=X-X[0]
    dist=cdist(X,X)
    record=[]
    frozen=dict(X=X,ids=ids,label=label,EPS=EPS,ALPHA=ALPHA,DELTA=DELTA,
                NCAL=NCAL,seed=CAL_SEED,order=k,p=p,failure=failure)
    for name,S in CATALOGS.items():
        Q=np.linalg.qr(M[S].T,mode='reduced')[0]
        assert np.max(abs((M[S]@Q)@Q.T-M[S]))<1.e-10
        Z=np.empty((NCAL,len(X)),order='F')
        Z.fill(np.nan)
        Z[:,S]=np.random.default_rng(CAL_SEED).standard_normal((NCAL,Q.shape[1]))@(M[S]@Q).T
        T=[]; A=[]
        for i in S:
            J=S[label[S]!=label[i]]
            d=dist[i,J]
            assert d.min()>0
            # l_j-l_i under null i. Log of the sum of opposite likelihood ratios.
            stat=logsum(Z[:,J]-Z[:,i,None]-.5*d**2)
            threshold=max(0.,np.partition(stat,k-1)[k-1])
            # Deterministic comparison: maximum LR with analytic Gaussian union bound.
            def ub(t):
                return ndtr(EPS-.5*d-t/d).sum()
            upper=0. if ub(0)<=ALPHA else brentq(lambda t:ub(t)-ALPHA,0.,100.)+1.e-10
            assert ub(upper)<=ALPHA+1.e-13
            T.append(threshold); A.append(upper)
            record.append(dict(library=name,id=ids[i],label=label[i],opponents=len(J),
                        min_d=d.min(),logsum_threshold=threshold,max_threshold=upper,
                        union_bound=ub(upper),ncal=NCAL,rank=k,nominal_tail=p,
                        simultaneous_failure=failure))
        frozen[name+'_T']=np.array(T)
        frozen[name+'_A']=np.array(A)
        frozen[name+'_S']=S
    rows('robust_calibration.csv',record)
    np.savez_compressed(CACHE,**frozen)
    print('Frozen at',CACHE,'null tail, rank, simultaneous failure bound:',p,k,failure,flush=True)


def confidence(l0,l1):
    # Empty and mixed sets are both abstentions. Entries encode 0 open, 1 connected.
    return np.where(l0==l1,-1,l1.astype(np.int8))


def threshold(v,p=.95):
    t=np.log(p/(1.-p))
    return np.where(v>t,1,np.where(v< -t,0,-1))


class Selective:
    """Decisions on arrays of whitened vectors. Labels are returned as 0,1 or -1."""
    def __init__(self):
        with np.load(CACHE,allow_pickle=False) as data:
            self.f={key:data[key] for key in data.files}
        assert np.array_equal(self.f['ids'],ids) and np.array_equal(self.f['label'],label)
        assert self.f['EPS']==EPS and self.f['ALPHA']==ALPHA and self.f['DELTA']==DELTA
        self.X=self.f['X']
        self.center=self.X[0]
        self.U=self.X-self.center
        self.penalty=.5*np.sum(self.U**2,axis=1)

    def scores(self,x):
        z=x-self.center
        return z@self.U.T-self.penalty,np.einsum('ij,ij->i',z,z)

    def rank(self,score,norm2,library='full',all_rules=False):
        S=self.f[library+'_S']
        t=self.f[library+'_T']
        a=self.f[library+'_A']
        i0=label[S]==0
        i1=~i0
        u0=score[:,S[i0]]
        u1=score[:,S[i1]]
        m0,m1=u0.max(axis=1),u1.max(axis=1)
        z0,z1=logsum(u0),logsum(u1)
        # At least one template survives in class 0/1.
        l0=(u0+t[i0]).max(axis=1)>=z1
        l1=(u1+t[i1]).max(axis=1)>=z0
        core=confidence(l0,l1)
        far=norm2-2*np.maximum(m0,m1)>MAX_RESID
        gated=np.where(far,-1,core)
        debug={'empty':~l0&~l1,'mixed':l0&l1,'far':far,'veto':far&(core>=0)}
        if not all_rules:
            return gated,debug
        deterministic=confidence((u0+a[i0]).max(axis=1)>=m1,(u1+a[i1]).max(axis=1)>=m0)
        odds=z1-z0+np.log(i0.sum()/i1.sum())
        return {'rank':core,'screened':gated,'analytic':deterministic,
                'bayes95':threshold(odds),'bayes99':threshold(odds,.99),
                'bayes50':(odds>0).astype(np.int8)},debug

    def predict(self,obs,library='full'):
        arr=np.asarray(obs,dtype=float)
        if arr.ndim==4:arr=arr[None]
        if arr.shape[1:]!=(2,17,12,2) or not np.isfinite(arr).all():
            raise ValueError('Expected finite [batch,2,17,12,2] TE,TM, periods, stations, (ln rho, deg).')
        return self.rank(*self.scores((arr/[.05,1.5]).reshape(len(arr),-1)),library=library)


def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--calibrate',action='store_true')
    ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--observation',type=Path)
    args=ap.parse_args()
    if args.observation:
        d,flags=Selective().predict(np.load(args.observation,allow_pickle=False))
        for i,x in enumerate(d):
            print(i,{-1:'abstain',0:'open',1:'connected'}[int(x)],
                  {k:bool(v[i]) for k,v in flags.items()})
        return
    if args.calibrate or not args.evaluate:
        calibrate()
    if args.evaluate or not args.calibrate:
        from robust_evaluate import evaluate
        evaluate()


if __name__=='__main__': cli()
