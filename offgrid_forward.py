"""Locked, paired off-grid stress study. See offgrid_plan.md. No classifier fitting."""
from forward_te import solve
from forward_tm import operator,material
from decision import DATA, rows, models, stations, periods, raw
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import qmc
from scipy.sparse.linalg import spsolve
from scipy.ndimage import label as components
from pilot import tm_fv as fv
import numpy as np
import argparse,time
import scipy.linalg as la

def panel(confirm=False):
    S=(np.random.default_rng(281123).random((64,7)) if confirm else
       qmc.Sobol(d=7,scramble=True,seed=20261213).random_base2(5))
    out=[]
    for i,(a,b,c,d,e,f,g) in enumerate(S):
        h=.5+b
        z=10.1+c*(4.8-h)
        for role in range(3):
            out.append(dict(id=f'B{i:02d}_{role}',block=i,role=('bridge','gap','seam')[role],
                   label=int(role==0),rho=9**a,h=h,z=z,g=0. if role==0 else .3+.9*d,
                   seam=11*(40/11)**e if role==2 else 300.,style='trim',cover=80+40*f,offset=-1+2*g))
    if confirm:
        for s in out:s['id']='C'+s['id'][1:]
    return out

def grids(spec,m):
    xp,zp=fv.mesh(m,144.,144.)
    def pieces(knots):
        y=[]
        for l,r in zip(knots[:-1],knots[1:]):
            if r<=l: continue
            n=max(4,int(np.ceil(9*(r-l)**.65)))*m
            u=np.arange(n)/n
            y.append(l+(r-l)*u*u*(3-2*u))
        return np.concatenate(y)
    gap=spec[1]['g']/2
    z=spec[1]['z']
    X=np.r_[pieces(sorted(set([0.,gap,1.,6.,6.+gap,7.]))),xp[xp>=7]]
    Z=np.r_[zp[zp<10],pieces([10.,z,z+spec[1]['h'],15.]),zp[zp>=15]]
    assert np.all(np.diff(X)>0) and np.all(np.diff(Z)>0)
    return X,Z

def obs(Z,T):
    return np.stack([np.log(abs(Z)**2*T/(2*np.pi*fv.MU)),np.angle(Z,deg=True)],axis=-1)

def bias(z,T,cover):
    # One-dimensional FV area-normalized surface impedance and its continuum counterpart.
    a=2j*np.pi*fv.MU/T
    dz=np.diff(z)
    r=np.where(z[:-1]<10,cover,300.)
    g=2/(dz[:-1]/r[:-1]+dz[1:]/r[1:])
    v=a*1.e6*dz
    v[1:]+=g
    v[:-1]+=g
    rhs=np.zeros_like(v)
    rhs[0]=2*cover/dz[0]
    v[0]+=rhs[0]
    v[-1]+=1/(dz[-1]/600.+1/np.sqrt(a*1.e6*300.))
    H=la.solve_banded((1,1),np.vstack([np.r_[0.,-g],v,np.r_[-g,0.]]),rhs)[0]
    Z0=np.sqrt(a*300.)
    t=np.tanh(10000*np.sqrt(a/cover))
    Zc=np.sqrt(a*cover)
    Zb=Zc*(Z0+Zc*t)/(Zc+Z0*t)
    return obs(2*cover*(1-H)/(1000*dz[0]),T)-obs(Zb,T)

def task(arg):
    spec,m=arg
    x,z=grids(spec,m)
    samples=np.abs(np.r_[stations,stations-spec[1]['offset']])
    a=(z[:-1]<10)
    out=np.empty((2,len(spec),2,len(periods),24,2))
    residual=0.
    mt=[]
    for s in spec:
        r=material(x,z,s)
        assert components(np.hstack([r[:,::-1],r])<10)[1]==2-s['label']
        mt.append(r)
    for k,co in enumerate([100.,spec[1]['cover']]):
        for n,T in enumerate(periods):
            out[k,:,0,n]=solve(T,96,m*192,range(len(spec)),catalogue=spec,cover=co,offset=spec[1]['offset'])
            b=bias(z,T,co)
            for j,r in enumerate(mt):
                r[a,:]=co
                A,rhs=operator(x,z,T,r)
                H=spsolve(A,rhs,permc_spec='MMD_AT_PLUS_A',use_umfpack=False)
                res=np.max(abs(A@H-rhs))/np.max(abs(rhs))
                residual=max(residual,res)
                Z=2*co*(1-H[:len(x)-1])/(1000*z[1])
                out[k,j,1,n]=obs(np.interp(samples,(x[1:]+x[:-1])/2,Z),T)-b
    assert residual<1.e-8 and np.isfinite(out).all()
    return out,residual

def calc(pool,spec,m):
    start=time.perf_counter()
    allY=[]
    for i,(y,res) in enumerate(pool.map(task,[(spec[i:i+3],m) for i in range(0,len(spec),3)])):
        allY.append(y)
        print('m',m,'batch',i+1,'residual',res,'elapsed',round(time.perf_counter()-start,1),flush=True)
    return np.concatenate(allY,axis=1)
def save(name,Y,spec):
    # First array uses only the prespecified baseline and combined shift.
    # Second array isolates the cover perturbation and the displacement.
    np.savez_compressed(DATA/name,y=np.stack([Y[0,...,:12,:],Y[1,...,12:,:]]),
                     separate=np.stack([Y[1,...,:12,:],Y[0,...,12:,:]]),
                     label=[s['label'] for s in spec],ids=[s['id'] for s in spec])
def run(workers):
    spec=panel()
    rows('offgrid_design.csv',spec)
    with ProcessPoolExecutor(workers) as pool:
        Y=calc(pool,spec,1)
        save('offgrid.npz',Y,spec)
        Fine=calc(pool,spec[:12],2)
        save('offgrid_fine.npz',Fine,spec[:12])
        original=[dict(models[i],cover=100.,offset=0.) for i in [0,14,13]]
        for m in [1,2]:
            B=pool.submit(task,(original,m)).result()[0]
            errs=[]
            for i,mode in enumerate(['TE','TM']):
                ref=raw(mode)[[0,14,13]]
                errs.append(np.linalg.norm(((B[0,:,i,:,:12,:]-ref)/fv.SIG).reshape(3,-1),axis=1))
            np.savez_compressed(DATA/f'offgrid_anchor{m}.npz',y=B[0,:,:,:,:12,:],err=errs)
            print('anchor',m,errs)
    records=[]
    for env,A,B in zip(['base','nuisance','cover','offset'],
                    [Y[0,...,:12,:],Y[1,...,12:,:],Y[1,...,:12,:],Y[0,...,12:,:]],
                    [Fine[0,...,:12,:],Fine[1,...,12:,:],Fine[1,...,:12,:],Fine[0,...,12:,:]]):
        for i in range(len(B)):
            e=(A[i]-B[i])/fv.SIG
            delta=e-(A[i-i%3]-B[i-i%3])/fv.SIG
            records.append(dict(env=env,id=spec[i]['id'],TE=np.linalg.norm(e[0]),TM=np.linalg.norm(e[1]),
                                joint=np.linalg.norm(e),contrast_movement=np.linalg.norm(delta)))
    rows('offgrid_check.csv',records)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--confirm',action='store_true')
    opt=ap.parse_args()
    if opt.confirm:
        spec=panel(True)
        rows('confirm_design.csv',spec)
        with ProcessPoolExecutor(opt.workers) as pool:
            Y=calc(pool,spec,1)
            save('confirm.npz',Y,spec)
    else:
        run(opt.workers)
