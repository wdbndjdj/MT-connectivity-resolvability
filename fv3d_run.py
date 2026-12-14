"""Run all 3-D cases. Writes deterministic numerical tables, no timing columns."""
import argparse,csv,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import fv3d as f
import numpy as np

lengths=(2.,8.,80.,np.inf)
indices=(14,15,16)
configs={'base':(2,120.,1.e-8),'fine':(4,120.,1.e-8),
         'domain':(2,210.,1.e-8),'air':(2,120.,1.e-10),
         'refine':(6,120.,1.e-8)}
def run(case):
    cfg,mode,L,t=case
    T=10.**((t-12)/4)
    m,extent,air=configs[cfg]
    t0=time.perf_counter()
    M=f.Maxwell(mode,T,m,L,extent,air)
    common=dict(config=cfg,mode=mode,strike_km=L,period_s=T,
                m=m,extent_km=extent,air_Sm=air,nx=len(M.x.d),ny=len(M.y.d),nz=len(M.z.d))
    Y,R=[],[]
    rows=[]
    for i in (0,13):
        y,r=M.solve(i)
        Y.append(y)
        del r['seconds']
        rows.append(dict(**common,model=f.models[i]['id'],**r))
    p=f.obs(M.Zp,T)
    exact=f.obs(f.impedance_reference(T),T)
    test=dict(**common,lnrho_primary=p[0],phase_primary=p[1],
              lnrho_exact=exact[0],phase_exact=exact[1],
              max_error_sigma=np.max(abs((p-exact)/f.SIG)))
    op,fl=Y
    d=np.sqrt(2)*np.linalg.norm((fl-op)/f.SIG)
    for j,x in enumerate(f.stations):
        k=np.searchsorted(f.stations[f.IX],abs(x))
        a,b=op[k],fl[k]
        R.append(dict(**common,x_km=x,lnrho_open=a[0],phase_open_deg=a[1],
            lnrho_floor=b[0],phase_floor_deg=b[1],delta_lnrho=b[0]-a[0],delta_phase_deg=b[1]-a[1]))
    print("%s %s L=%g T=%.4g d=%.6g %.1fs"%(cfg,mode,L,T,d,time.perf_counter()-t0),flush=True)
    return rows,test,R

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--only',choices=list(configs))
    args=parser.parse_args()
    f.DATA.mkdir(exist_ok=True)
    for cfg in ([args.only] if args.only else configs):
        settings=[(cfg,mode,L,t) for t in reversed(indices) for L in (80.,8.,2.,np.inf)
                  for mode in ('TM','TE') if cfg!='refine' or L in (2.,8.,np.inf)]
        n=min(args.workers,2 if cfg=='refine' else 4)
        with ProcessPoolExecutor(max_workers=n) as ex:
            results=list(ex.map(run,settings))
        diagnostics,tests,stations=zip(*results)
        write(f.DATA/f'fv3d_{cfg}_solves.csv',sum(diagnostics,[]))
        write(f.DATA/f'fv3d_{cfg}_primary.csv',tests)
        write(f.DATA/f'fv3d_{cfg}_stations.csv',sum(stations,[]))

if __name__=='__main__': main()

