"""Additional core geometries at six withheld conductor resistivities.

Uses the common mesh from forward_tm, without modifying the design library.
Examples: python -B supplement_tm.py --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import forward_tm as tm
import numpy as np

resistivities = (2.,4.,5.,6.,7.,8.)
extra = [dict(s, rho=rho, id=f"R{rho:.0f}_{s['id']}")
         for rho in resistivities for s in tm.models[:16]]
assert len(extra)==96

def job(arg):
    m,t=arg
    x,z=tm.mesh(m)
    ext=tm.Exterior(x,z,tm.periods[t])
    out=[ext.response(s, t in (0,12,16) and i==14) for i,s in enumerate(extra)]
    y,res,direct=zip(*out)
    print(f"m={m} T={tm.periods[t]:.6g} s ({len(out)} models)",flush=True)
    return t,np.array(y),np.array(res),np.array(direct),ext.bias

def compute(m,workers):
    start=perf_counter()
    x,z=tm.mesh(m)
    tasks=[(m,t) for t in reversed(range(len(tm.periods)))]
    with ProcessPoolExecutor(workers) as pool:
        results=sorted(pool.map(job,tasks),key=lambda a:a[0])
    _,y,res,err,bias=zip(*results)
    y=np.swapaxes(y,0,1)
    assert y.shape==(96,17,12,2)
    assert np.all(np.isfinite(y)) and np.max(abs(y[...,1]))<90
    assert np.array_equal(y,y[:,:,::-1])
    name="interp_tm.npz" if m==1 else "interp_tm_fine.npz"
    np.savez_compressed(tm.DATA/name,ids=[s['id'] for s in extra],y=y,
        rho=[s['rho'] for s in extra],local_id=np.tile(np.arange(16),len(resistivities)),
        periods=tm.periods,stations=tm.stations,x=x,z=z,
        reduced_residual=np.array(res).T,direct_error=np.array(err).T,
        background_bias=np.array(bias))
    print(name,'seconds',perf_counter()-start,'max residual',np.max(res),
          'max verification error / sigma',np.nanmax(err),flush=True)

def review():
    b=np.load(tm.DATA/'interp_tm.npz')
    f=np.load(tm.DATA/'interp_tm_fine.npz')
    for q,n in ((b,'tm.npz'),(f,'tm_fine.npz')):
        ref=np.load(tm.DATA/n)
        for key in ('periods','stations','x','z'):
            assert np.array_equal(q[key],ref[key])
        assert list(q['ids'])==[s['id'] for s in extra]
    coarse,fine=b['y'],f['y']
    norm=lambda v: float(np.linalg.norm(v/tm.SIG))
    rows=[]
    for i,s in enumerate(extra):
        j=(i//16)*16
        c,h=coarse[i]-coarse[j],fine[i]-fine[j]
        rows.append(dict(id=s['id'],rho=s['rho'],label=s['label'],norm_change=norm(fine[i]-coarse[i]),
                         d_open_coarse=norm(c),d_open_fine=norm(h),contrast_change=norm(c-h),
                         relative_contrast_change=norm(c-h)/norm(h) if i!=j else 0.))
    tm.save_rows('tm_interpolation.csv',rows)
    for key in ('norm_change','contrast_change','relative_contrast_change'):
        print(key,max(rows,key=lambda row: row[key]))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--only',choices=['base','check','review'])
    args=ap.parse_args()
    tm.DATA.mkdir(exist_ok=True)
    if args.only in (None,'base'): compute(1,args.workers)
    if args.only in (None,'check'): compute(2,args.workers)
    if args.only in (None,'review'): review()
