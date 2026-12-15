"""Extend pilot/tm_fv.py to the common mesh and geometry catalogue in design.py.

Use python -B forward_tm.py for the full run or --only base / --only check.
All lengths in km, Z in ohms. Fields at mirror stations are repeated *means*.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu, spsolve
from design import models, periods, stations
from pilot import tm_fv as fv

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIG = fv.SIG

def mesh(m):
    """Common grid, including interfaces of *all* models, and old exterior grid."""
    def refined(knots):
        out = []
        for a, b in zip(knots[:-1], knots[1:]):
            n = int(np.ceil(8*(b-a)**.65))*m
            u = np.arange(n)/n
            out.append(a + (b-a)*u*u*(3.-2.*u))
        return np.concatenate(out)
    xs, zs = {0., 1., 7.}, {10., 15.}
    for s in models:
        half = s['g']/2
        xs.add(half)
        if s['style'] == 'trim':
            xs.add(6+half)
        if s['style'] == 'slot':
            xs.update((4-(1-half)/2, 4+(1-half)/2))
        zs.update((s['z'], s['z']+s['h']))
    xp, zp = fv.mesh(m, 144., 144.)
    x = np.r_[refined(sorted(xs)), xp[xp>=7]]
    z = np.r_[zp[zp<10], refined(sorted(zs)), zp[zp>=15]]
    assert np.all(np.diff(x)>0) and np.all(np.diff(z)>0)
    return x, z

def material(x, z, s):
    X = (x[:-1]+x[1:])/2
    Z = ((z[:-1]+z[1:])/2)[:,None]
    half = s['g']/2
    strip = (Z>s['z']) & (Z<s['z']+s['h'])
    band = (Z>10) & (Z<15)
    edited = (X>half) & (X<7)
    if s['style']=='trim':
        edited &= X<6+half
    elif s['style']=='slot':
        edited &= abs(X-4)>(1-half)/2
    else:
        assert s['style']=='fill'
    body = band & np.where(strip, edited, (X>1) & (X<7))
    seam = strip & (X<half)
    wanted = 6.*band + (1.-half)*strip*(s['style']=='fill')
    assert np.max(abs(body @ np.diff(x)-wanted.ravel()))<1.e-10
    assert abs(np.diff(z) @ seam @ np.diff(x)-s['h']*half)<1.e-10
    rho = np.where(Z<10, 100., np.where(body, s['rho'], 300.))
    rho[seam] = s.get('seam',300.)
    assert np.array_equal(body, rho<10)
    return rho

def operator(x,z,T,rho):
    """Same two-point flux and boundary terms as pilot/tm_fv.py, in sparse form."""
    dx, dz = np.diff(x), np.diff(z)[:,None]
    nx = len(dx)
    a = 2j*np.pi*fv.MU*1.e6/T
    gx = 2*dz / (dx[:-1]/rho[:,:-1] + dx[1:]/rho[:,1:])
    gz = 2*dx / (dz[:-1]/rho[:-1] + dz[1:]/rho[1:])
    d = a*(dx*dz)
    d[:,:-1]+=gx
    d[:,1:]+=gx
    d[:-1]+=gz
    d[1:]+=gz
    b = np.zeros_like(d)
    b[0] = 2*dx*rho[0]/dz[0]
    d[0]+=b[0]
    d[-1]+=dx / (dz[-1]/(2*rho[-1])+1/np.sqrt(a*rho[-1]))
    hx = -np.pad(gx, ((0,0),(0,1))).ravel()[:-1]
    hz = -gz.ravel()
    A = diags((hz,hx,d.ravel(),hx,hz),(-nx,-1,0,1,nx),format='csc')
    return A, b.ravel()

class Exterior:
    """Eliminate the fixed exterior once per period, including a one-cell halo
    in the variable subdomain so edges crossing the partition never change.
    """
    def __init__(self,x,z,T,cover=100.):
        self.x,self.z,self.T = x,z,T
        self.cover=cover
        nx = len(x)-1
        mask = np.zeros((len(z)-1,nx),bool)
        mask[np.searchsorted(z,10)-1:np.searchsorted(z,15)+1,
             :np.searchsorted(x,7)+1] = True
        self.inner = i = np.flatnonzero(mask)
        outer = e = np.flatnonzero(~mask)
        assert np.array_equal(e[:nx], np.arange(nx))
        back=fv.material(x,z,'background')
        back[z[:-1]<10]=cover
        A,b = operator(x,z,T,back)
        Ei = A[e,:][:,i]
        self.boundary = j = np.unique(Ei.nonzero()[1])
        K = Ei[:,j]
        lu = splu(A[e,:][:,e].tocsc(),permc_spec='MMD_AT_PLUS_A')
        h0 = lu.solve(b[e])
        self.h0 = h0[:nx].copy()
        self.top = np.empty((nx,len(j)), complex)
        D = np.empty((len(j),len(j)), complex)
        for start in range(0,len(j),24):
            sl = slice(start,start+24)
            he = lu.solve(K[:,sl].toarray())
            self.top[:,sl] = he[:nx]
            D[:,sl] = K.T @ he
        self.update = csc_matrix((D.ravel(), (np.repeat(j,len(j)),np.tile(j,len(j)))),
                                 shape=(len(i),len(i)))
        self.rhs = b[i].copy()
        self.rhs[j] -= K.T @ h0
        if cover!=100.:
            from offgrid_forward import bias
            self.bias=bias(z,T,cover)
            return
        self.bias = (fv.solve(np.array([0.,1.,3.,5.,7.,9.,11.,12.]),z,'background',T)[0]
                     - fv.reference('background',T))
        assert np.max(np.ptp(self.bias,axis=0))<1.e-7
        self.bias = self.bias.mean(axis=0)
    def response(self,s,verify):
        x,z,T = self.x,self.z,self.T
        rho=material(x,z,s)
        rho[z[:-1]<10]=self.cover
        A,b = operator(x,z,T,rho)
        S = A[self.inner,:][:,self.inner] - self.update
        u = spsolve(S,self.rhs,permc_spec='MMD_AT_PLUS_A',use_umfpack=False)
        err = np.max(abs(S@u-self.rhs))/np.max(abs(self.rhs))
        assert err<1.e-8
        ht = self.h0 - self.top @ u[self.boundary]
        def obs(h):
            flux = 2*self.cover*(1-h)/z[1]
            Z = np.interp(abs(stations),(x[1:]+x[:-1])/2,flux)/1000
            return np.column_stack((np.log(abs(Z)**2*T/(2*np.pi*fv.MU)),np.angle(Z,deg=True)))
        y = obs(ht)
        direct_err = np.nan
        if verify:
            v = spsolve(A,b,permc_spec='MMD_AT_PLUS_A',use_umfpack=False)
            direct_err = np.max(abs((obs(v[:len(ht)])-y)/SIG))
            assert direct_err<1.e-6
        return y-self.bias, err, direct_err

def batch(args):
    m, ids, t = args
    x,z = mesh(m)
    start = time.perf_counter()
    ext = Exterior(x,z,periods[t])
    out = []
    for n,i in enumerate(ids):
        out.append(ext.response(models[i], n==0 and t in (0,12,16)))
    y,res,err = zip(*out)
    print("m=%d T=%.6g n=%d time=%.2fs" % (m,periods[t],len(y),time.perf_counter()-start),flush=True)
    return t,np.array(y),np.array(res),np.array(err),ext.bias

def compute(m,ids,workers,out):
    x,z = mesh(m)
    print('Mesh',len(x)-1,len(z)-1,'models',len(ids),'workers',workers,flush=True)
    jobs = [(m, ids, t) for t in reversed(range(len(periods)))]
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        results = sorted(pool.map(batch,jobs),key=lambda k:k[0])
    _,y,res,err,bias = zip(*results)
    y = np.swapaxes(y,0,1)
    assert np.all(np.isfinite(y)) and np.max(abs(y[:,:,:,1]))<90
    assert np.array_equal(y,y[:,:,::-1])
    np.savez_compressed(out, ids=[models[i]['id'] for i in ids],y=y,
        periods=periods, stations=stations, x=x, z=z, reduced_residual=np.array(res).T,
        direct_error=np.array(err).T, background_bias=np.array(bias))
    print(out.name,'seconds',time.perf_counter()-start,'max residual',np.max(res),
          'max verification error / sigma',np.nanmax(err),flush=True)

def save_rows(filename,rows):
    with (DATA/filename).open('w',encoding='utf-8',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def verify_geometry(x,z):
    """4-neighbour connectivity of full cross-sections, including internal slots."""
    from scipy.ndimage import label
    for s in models:
        r = material(x,z,s)
        b = r<10
        merged,n = label(np.c_[b[:,::-1],b])
        assert n==2-s['label'],s
        assert not np.any(merged[:,0]) and not np.any(merged[:,-1])

def pilot_contrasts():
    """Raw contrasts from the archived fine-grid benchmark; no common offset needed."""
    with (HERE/'pilot/tm_fv.csv').open(encoding='utf-8-sig') as fp:
        rows = [r for r in csv.DictReader(fp) if int(r['m'])==4]
    assert len(rows)==17*6
    assert np.allclose([float(r['T_s']) for r in rows],np.repeat(periods,6))
    assert np.allclose([float(r['x_km']) for r in rows],np.tile(fv.X,17))
    def array(key):
        out = np.array([[float(r[key+'_lnrho']),float(r[key+'_phase_deg'])] for r in rows])
        yy = out.reshape(len(periods),6,2)
        return np.concatenate([yy[:,::-1],yy],axis=1)
    return {1: array('roof')-array('open'),13: array('floor')-array('open')}

def review():
    """Geometric checks and convergence of individual means and all cross-label contrasts."""
    coarse = np.load(DATA/'tm.npz')
    fine = np.load(DATA/'tm_fine.npz')
    for q in (coarse,fine):
        assert np.array_equal(q['ids'], [s['id'] for s in models])
        assert np.allclose(q['periods'],periods) and np.allclose(q['stations'],stations)
        verify_geometry(q['x'],q['z'])
    c,f = coarse['y'],fine['y']
    norm = lambda e: float(np.linalg.norm(e/SIG))
    truth = pilot_contrasts()
    rows=[]
    for method, y in [('coarse',c),('fine',f)]:
        for j,ref in truth.items():
            v=y[j]-y[0]
            rows.append(dict(grid=method,pair='M000-'+models[j]['id'],d=norm(v),
                            pilot_d=norm(ref),contrast_change=norm(v-ref),
                            relative_contrast_change=norm(v-ref)/norm(ref)))
    save_rows('tm_benchmark.csv',rows)
    for row in rows: print(row)
    rows=[]
    for i,s in enumerate(models):
        change = f[i]-c[i]
        rows.append(dict(id=s['id'],group=s['group'],label=s['label'],rho=s['rho'],
                         norm_change=norm(change),max_channel_change=float(np.max(abs(change/SIG)))))
    save_rows('tm_means.csv',rows)
    print('max mean change',max(rows,key=lambda r:r['norm_change']))
    pairs=[]
    for i,s in enumerate(models):
        if s['label']==0: continue
        for j,t in enumerate(models):
            if t['label']==1: continue
            vc,vf = c[i]-c[j], f[i]-f[j]
            pairs.append(dict(connected=s['id'],disconnected=t['id'],d_coarse=norm(vc),
                d_fine=norm(vf),contrast_change=norm(vf-vc),relative_contrast_change=norm(vf-vc)/norm(vf)))
    save_rows('tm_cross_label.csv',pairs)
    print(len(pairs),'pairs')
    for key in ['d_coarse','d_fine','contrast_change','relative_contrast_change']:
        print(key,(min if key.startswith('d_') else max)(pairs,key=lambda r:r[key]))
    print('direct solver error',max(np.nanmax(q['direct_error']) for q in (coarse,fine)))
    print('relative Schur residual',max(np.max(q['reduced_residual']) for q in (coarse,fine)))
    print('background errors', [np.max(abs(q['background_bias']/SIG)) for q in (coarse,fine)])
    return pairs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--only',choices=['base','check','review'])
    args=parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if args.only in (None,'base'):
        compute(1,list(range(len(models))),args.workers,DATA/'tm.npz')
    if args.only in (None,'check'):
        compute(2,list(range(len(models))),args.workers,DATA/'tm_fine.npz')
    if args.only in (None,'review'):
        review()

if __name__=='__main__':
    main()
