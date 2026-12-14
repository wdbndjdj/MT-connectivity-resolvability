"""Near-matching risks for the 48-model core and a 144-case extension. No simulation.

Full 17-period, joint TE+TM, iid reference noise only. Reads forward archives
and model metadata directly. The 3-point support and the assignment procedure
are design choices made after inspecting the synthetic means. The bounds hold
for these fixed means, including the 45 with zero prior mass.
"""
import csv
import os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root
from scipy.spatial.distance import cdist
from scipy.special import ndtr, roots_hermitenorm, softmax

DATA=Path(__file__).resolve().parent/'data'
SUPPORT=['M103','M099','M111']       # disconnected, roof, floor
LIMIT=10.
N=200000
PAD=1.e-11                          # engineering tolerance, not directed rounding


def write(name,rows):
    with (DATA/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(grid):
    with (DATA/'models.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['group'] in ('open','main')]
    ids=np.array([r['id'] for r in rows])
    lab=np.array([int(r['label']) for r in rows])
    rho=np.array([float(r['rho']) for r in rows])
    assert len(ids)==len(set(ids))==48 and lab.sum()==15
    files=('te','tm') if grid=='coarse' else ('te_check','tm_fine')
    whitened=[]
    for file in files:
        with np.load(DATA/(file+'.npz')) as f:
            sel=[list(f['ids']).index(i) for i in ids]
            obs=f['y'][sel]
        assert obs.shape==(48,17,12,2)
        whitened.append((obs/[.05,1.5]).reshape(len(ids),-1))
    return np.hstack(whitened),ids,lab,rho


def basis(x,i,j,k):
    """Two orthonormal axes. Templates j,k have equal positive x coordinate."""
    a,b=x[j]-x[i],x[k]-x[i]
    v=(b-a)/np.linalg.norm(b-a)
    r=a-(a@v)*v
    g=np.linalg.norm(r)
    w=r/g
    X,Y=(x-x[i])@w,(x-x[i])@v
    assert abs(v@w)<1.e-12 and abs(X[k]-g)<1.e-11
    assert Y[j]<0<Y[k]
    return X,Y,g


def solve(grid):
    x,ids,lab,rho=load(grid)
    i,j,k=[list(ids).index(u) for u in SUPPORT]
    assert list(lab[[i,j,k]])==[0,1,1]
    X,Y,g=basis(x,i,j,k)
    a,b=Y[j],Y[k]
    sign=1-2*lab
    # Joint density ratio of the two connected templates against M103.
    # o = log prior odds relative to M103. Connected iff X >= threshold.
    def threshold(z,o):
        return g/2-np.logaddexp(o[0]+a*z-.5*a*a,o[1]+b*z-.5*b*b)/g

    def prob(m,z,o):
        return ndtr(sign[m]*(X[m]-threshold(Y[m]+z,o)))

    # The quadrature for fitting the prior is not used for the risk bounds.
    nodes,weights=roots_hermitenorm(256)
    weights=weights/np.sqrt(2*np.pi)
    def equations(o):
        e0=prob(i,nodes,o)@weights
        return [prob(m,nodes,o)@weights-e0 for m in (j,k)]
    fit=root(equations,[-.3,-1.3],tol=1.e-11)
    assert fit.success and np.max(np.abs(fit.fun))<1.e-10
    odds=fit.x
    prior=np.zeros(len(ids))
    prior[[i,j,k]]=softmax([0.,*odds])

    # Uniform second-derivative bound for f=phi(z) Phi(sign*(X-h(Y+z))).
    c=1/np.sqrt(2*np.pi)
    d=c*np.exp(-.5)
    p=max(abs(a),abs(b))/g
    q=(a-b)**2/(4*g)
    second=c+2*d*c*p+c*(d*p*p+c*q)
    width=2*LIMIT/N
    error=2*LIMIT*width**2*second/24 + 2*ndtr(-LIMIT)
    nodes=width*(np.arange(N)+.5)-LIMIT
    weights=width*c*np.exp(-.5*nodes**2)

    # Nearest template selects the resistivity group, not the final label.
    # If any other group beats the true template, bound this event by a sum
    # of simple normal tails. No independence from the second stage is needed.
    dist=cdist(x,x)
    across=rho[:,None]!=rho[None,:]
    select=np.where(across,ndtr(-.5*dist),0.).sum(axis=1)
    within=np.full(len(ids),np.nan)
    for start,rs in [(0,1),(49,3)]:
        # Same one-open, two-connected support pattern gives an explicit axis.
        A,B,G=basis(x,*[list(ids).index(f'M{n+start:03d}') for n in (5,1,13)])
        sel=rho==rs
        assert A[sel&(lab==0)].max()<1.e-9 and A[sel&(lab==1)].min()>G-1.e-9
        within[sel]=ndtr(sign[sel]*(A[sel]-G/2))
        X[sel]=A[sel]
    check=np.zeros(len(ids))
    for m in np.flatnonzero(rho==9):
        within[m]=prob(m,nodes,odds)@weights
        calc=quad(lambda z:c*np.exp(-.5*z*z)*prob(m,z,odds),-LIMIT,LIMIT,
                  epsabs=2.e-14,epsrel=2.e-13)[0]
        check[m]=abs(calc-within[m])
    assert np.all(np.isfinite(within)) and max(check)<error
    tol=(rho==9)*error+PAD
    upper=within+tol+select
    lower=prior@np.maximum(0.,within-tol)
    assert lower<=max(upper)<.05 and max(upper)-lower<5.e-8
    summary=dict(grid=grid,lower=lower,upper=max(upper),bayes=prior@within,
                 prior_M103=prior[i],prior_M099=prior[j],prior_M111=prior[k],
                 g=g,a=a,b=b,midpoint_N=N,limit=LIMIT,second_bound=second,
                 quadrature_bound=error,roundoff_pad=PAD,quad_difference=max(check))
    for rs in (1,3,9):
        sel=rho==rs
        summary[f'select_bound_r{rs}']=max(select[sel])
        summary[f'within_r{rs}']=max(within[sel])
        summary[f'total_bound_r{rs}']=max(upper[sel])
    details=[dict(grid=grid,id=m,rho=rho[h],label=lab[h],prior=prior[h],
                  axis1=X[h],axis2=Y[h] if rho[h]==9 else '',
                  min_across=dist[h,across[h]].min(),select_bound=select[h],
                  within=within[h],numerical_allowance=tol[h],upper=upper[h])
             for h,m in enumerate(ids)]
    print(summary,flush=True)
    return summary,details


def dense(result):
    """Use a tilted axis to cover additional integer resistivity values.

    This rule is a post-hoc construction, not a prospective holdout experiment.
    The two root equations themselves use just M005, M099 and M103.
    """
    base=result[0]
    grid=base['grid']
    x,ids,lab,rho=load(grid)
    i,j,k,l=[list(ids).index(u) for u in SUPPORT+['M005']]
    X,Y,g=basis(x,i,j,k)
    a,b=Y[j],Y[k]
    odds=np.log([base['prior_M099'],base['prior_M111']])-np.log(base['prior_M103'])
    v=x[k]-x[j]
    v/=np.linalg.norm(v)
    w=(x[j]-x[i]-a*v)/g
    u=x[l]-x[i]-X[l]*w-Y[l]*v
    u/=np.linalg.norm(u)
    axes=np.stack((w,v,u))
    assert np.max(np.abs(axes@axes.T-np.eye(3)))<1.e-12
    def h(z):
        return g/2-np.logaddexp(odds[0]+a*z-.5*a*a,odds[1]+b*z-.5*b*b)/g
    nodes,weights=roots_hermitenorm(256)
    weights=weights/np.sqrt(2*np.pi)
    def eq(p):
        theta,c=p
        vals=[]
        for m in [l,j,i]:
            mx=(x[m]-x[i])@(w*np.cos(theta)-u*np.sin(theta))+c
            vals.append(ndtr((1-2*lab[m])*(mx-h(Y[m]+nodes)))@weights)
        return np.array(vals[:2])-vals[2]
    fit=root(eq,[.2,.03],tol=1.e-11)
    assert np.max(np.abs(fit.fun))<1.e-10
    theta,c=fit.x
    axis=w*np.cos(theta)-u*np.sin(theta)
    assert abs(axis@v)<1.e-12 and abs(axis@axis-1.)<1.e-12
    extra=[]
    for m in ('te','tm'):
        f='interp_'+m+('_fine' if grid=='fine' else '')+'.npz'
        with np.load(DATA/f) as data:
            assert np.array_equal(data['rho'],np.repeat([2,4,5,6,7,8],16))
            extra.append((data['y']/[.05,1.5]).reshape(96,-1))
    full=np.vstack((x,np.hstack(extra)))-x[i]
    all_lab=np.r_[lab,np.tile(lab[:16],6)]
    all_rho=np.r_[rho,np.repeat([2,4,5,6,7,8],16)].astype(int)
    x1=full@axis+c
    x2=full@v
    width=2*LIMIT/N
    nodes=width*(np.arange(N)+.5)-LIMIT
    weights=width*np.exp(-.5*nodes**2)/np.sqrt(2*np.pi)
    allowance=base['quadrature_bound']+PAD
    out=[]
    for m in range(len(full)):
        sign=1-2*all_lab[m]
        def prob(z):
            return ndtr(sign*(x1[m]-h(x2[m]+z)))
        risk=prob(nodes)@weights
        val=quad(lambda z:np.exp(-.5*z*z)*prob(z)/np.sqrt(2*np.pi),
                 -LIMIT,LIMIT,epsabs=2.e-14,epsrel=2.e-13)[0]
        assert abs(val-risk)<allowance
        out.append(dict(grid=grid,id=f'R{all_rho[m]}_G{m%16:02d}',rho=all_rho[m],
                        label=all_lab[m],x=x1[m],y=x2[m],risk=risk,
                        upper=risk+allowance,quad_difference=abs(val-risk)))
    out.sort(key=lambda r:r['id'])
    assert len(set(r['id'] for r in out))==144
    summary=dict(grid=grid,angle=theta,bias=c,lower=base['lower'],
                 upper=max(d['upper'] for d in out),allowance=allowance,
                 quad_difference=max(d['quad_difference'] for d in out))
    for r in range(1,10):
        summary[f'upper_r{r}']=max(d['upper'] for d in out if d['rho']==r)
    assert summary['lower']<=summary['upper']<.05
    print(summary,flush=True)
    return summary,out


if __name__=='__main__':
    results=[solve(grid) for grid in ('coarse','fine')]
    write('audit_core_rule.csv',[r for r,d in results])
    write('audit_core_models.csv',[m for r,d in results for m in d])
    extended=[dense(result) for result in results]
    write('audit_dense_rule.csv',[r for r,d in extended])
    write('audit_dense_models.csv',[m for r,d in extended for m in d])
