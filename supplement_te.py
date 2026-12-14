"""Intermediate resistivity sweep, coarse grids. Order matches supplement_tm.py."""
from forward_te import models,solve,periods,ProcessPoolExecutor,np,ROOT
sweep=[dict(m,rho=float(r)) for r in (2,4,5,6,7,8) for m in models[:16]]
def job(args):
    t,n=args
    models[:]=sweep
    return solve(t,96,n,range(len(sweep)))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name,n in [('interp_te',192),('interp_te_fine',384)]:
            out=np.stack(list(pool.map(job,[(t,n) for t in periods])),axis=1)
            np.savez_compressed(ROOT/'data'/f'{name}.npz',y=out,rho=[m['rho'] for m in sweep])
