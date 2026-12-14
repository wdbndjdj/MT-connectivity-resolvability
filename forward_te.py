"""Cosine Galerkin TE. Uniform cover, modal air admittance, exact interval integrals."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import sys, csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from design import models, periods, stations
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'pilot'))
import mt2d_pair as base
import connectivity as original

def sections(m):
    g,z,h,rho,style,seam=[m[k] for k in ('g','z','h','rho','style','seam')]
    plain=((1.,7.,rho),)
    if g==2.: return ((plain,5.),)
    r=g/2.
    if style=="slot":
        w=(1-r)/2
        rect=((r,4-w,rho),(4+w,7.,rho))
    else:
        rect=((r,7. if style=="fill" else 6.+r,rho),)
    if seam!=300.:
        rect+=((0.,r,seam),)
    assert abs(sum(b-a for a,b,c in rect if c<10)-(7.-r if style=='fill' else 6.))<1.e-12
    return tuple((mat,t) for mat,t in ((plain,z-10),(rect,h),(plain,15-z-h)) if t)

def solve(T,L,n,indices,*,catalogue=None,cover=100.,offset=None,rectangles=None,linearize=None):
    """Solve catalogue entries, or explicit piecewise-constant layer stacks.

    rectangles[i] has the same layout as sections(catalogue[i]). An optional
    callback receives the matched wave matrices for a discrete adjoint. Neither
    option changes the field equations or the original catalogue API.
    """
    if catalogue is None: catalogue=models
    k,_,phi=base.geometry(L,n,6.)
    if offset is not None:
        scale=np.full(n,np.sqrt(2.))
        scale[0]=1.
        phi=np.cos(np.outer(np.r_[stations,stations-offset],k))*scale
    a=2j*np.pi*base.MU*1.e6/T
    p=np.sqrt(k*k+a/cover)
    b=np.sqrt(k*k+a/300)
    e=np.exp(-10*p)
    r=(p-k)/(p+k)
    g=1+r*e**2
    A0=np.diag(p*(1-r*e**2)/g)
    f=np.zeros(n,complex)
    f[0]=e[0]
    @lru_cache(None)
    def gram(edge):
        return base.geometry(L,n,edge)[1]
    trace={}
    @lru_cache(16)
    def mode(mat):
        A=np.diag(b*b)
        for l,u,res in mat:
            A+=a*(1./res-1./300)*(gram(u)-gram(l))
        lam,V=np.linalg.eig(A)
        s=np.sqrt(lam)
        return V,V*s,s
    @lru_cache(14)
    def match(layers):
        (mat,t),*rest=layers
        V,Q,s=mode(mat)
        B=match(tuple(rest))@V if rest else b[:,None]*V
        decay=np.exp(-s*t)
        R=np.linalg.solve(Q+B,(Q-B)*decay)
        M=V+(V*decay)@R
        if linearize is not None:
            trace[layers]=(V,s,decay,R,M)
        N=Q-(Q*decay)@R
        return np.linalg.solve(M.T,N.T).T
    y=[]
    for i in indices:
        layers=sections(catalogue[i]) if rectangles is None else rectangles[i]
        adm=match(layers)
        E=np.linalg.solve(adm+A0,2*p*f/g)
        sur=(1+r)*e*(E-f)/g
        sur[0]+=1.
        q=-k*sur
        q[0]=p[0]
        Z=(a/1000)*(phi@sur)/(phi@q)
        if linearize is not None:
            surface_gradient=(phi/(phi@sur)[:,None]+phi*k/(phi@q)[:,None])*(1+r)*e/g
            linearize(layers,trace,adm+A0,E,surface_gradient,a,gram)
        y.append(np.c_[np.log(abs(Z)**2/abs(a*1.e-6)),np.angle(Z,deg=True)])
    y=np.array(y)
    assert np.isfinite(y).all() and np.max(abs(y[:,:12]-y[:,11::-1]))<1.e-8
    assert np.max(abs(y[:,:,1]))<90.
    gram.cache_clear()
    mode.cache_clear()
    match.cache_clear()
    return y

def task(args):
    T,L,n,ii=args
    return solve(T,L,n,ii)

def run(workers=5):
    t=time.perf_counter()
    original.tests()
    j=list(range(len(models)))
    test=j
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name,L,n,idx in [('te',96,192,j),('te_check',96,384,test),('te_anchor',144,576,[0,1,13])]:
            out=list(pool.map(task,[(T,L,n,idx) for T in periods]))
            Y=np.stack(out,axis=1)
            np.savez_compressed(ROOT/'data'/f'{name}.npz',ids=[models[i]['id'] for i in idx],y=Y,L=L,n=n)
            print(name, Y.shape, np.linalg.norm((Y[idx.index(13)]-Y[0])/base.SCALES), time.perf_counter()-t,flush=True)
    high=np.load(ROOT/'data/te_check.npz')['y']
    Y=np.load(ROOT/'data/te.npz')['y']
    with (ROOT/'data/te_check.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['id','absolute_change','contrast_change','contrast_fine'])
        for i,m in enumerate(test):
            ref=49*(m//49)
            c=(Y[m]-Y[ref])/base.SCALES
            h=(high[i]-high[test.index(ref)])/base.SCALES
            w.writerow([models[m]['id'],np.linalg.norm((Y[m]-high[i])/base.SCALES),np.linalg.norm(c-h),np.linalg.norm(h)])
if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 5)
