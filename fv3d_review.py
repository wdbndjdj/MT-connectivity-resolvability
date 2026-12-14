"""Reconstruct finite-strike contrasts, test sensitivity and compare the 2-D limit."""
import csv
from pathlib import Path
import fv3d as f
import numpy as np
from scipy.special import ndtr
from fv3d_run import configs,write,indices,lengths

periods=10.**((np.array(indices)-12.)/4.)
def read(cfg):
    def table(name):
        with (f.DATA/f'fv3d_{cfg}_{name}.csv').open(encoding='utf-8') as fp:
            return list(csv.DictReader(fp))
    yy={}
    for r in table('stations'):
        key=(r['mode'],float(r['strike_km']),int(np.argmin(abs(periods-float(r['period_s'])))))
        assert abs(periods[key[2]]-float(r['period_s']))<1.e-12
        yy.setdefault(key,np.full((12,2,2),np.nan))
        idx=int(np.searchsorted(f.stations,float(r['x_km'])))
        yy[key][idx]=[[float(r['lnrho_open']),float(r['phase_open_deg'])],
                      [float(r['lnrho_floor']),float(r['phase_floor_deg'])]]
        assert np.max(abs(yy[key][idx,1]-yy[key][idx,0]-[float(r['delta_lnrho']),
                      float(r['delta_phase_deg'])]))<1.e-12
    for y in yy.values():
        assert np.all(np.isfinite(y)) and np.all(y==y[::-1])
    diag=table('solves')
    assert len(diag)==2*len(yy)
    summary=dict(config=cfg,solves=len(diag),max_residual=max(float(r['residual']) for r in diag),
        max_iterations=max(int(r['iterations']) for r in diag),
        max_primary_sigma=max(float(r['max_error_sigma']) for r in table('primary')),
        max_unknowns=max(int(r['unknowns']) for r in diag))
    return yy,summary

def comparison():
    y={}
    summary=[]
    for name in configs:
        y[name],s=read(name)
        summary.append(s)
        print(s)
    write(f.DATA/'fv3d_checks.csv',summary)
    y['2D']={}
    for mode,filename,k in [('TM','tm_fine',13),('TE','te_anchor',2)]:
        data=np.load(f.DATA/(filename+'.npz'))
        assert data['ids'][k]=='M013' and data['ids'][0]=='M000'
        for t in range(3):
            raw=data['y']
            ref=raw[[0,k],indices[t]].transpose(1,0,2)
            for L in lengths:
                y['2D'][mode,L,t]=ref
    def select(key,mode,L,tt):
        modes=['TE','TM'] if mode=='Joint' else [mode]
        return np.stack([y[key][mo,L,t] for mo in modes for t in tt])/f.SIG
    def delta(a):
        return a[:,:,1]-a[:,:,0]
    norm=np.linalg.norm
    rows,change=[],[]
    for mode in ['TM','TE','Joint']:
        for L in lengths:
            for p,tt in [('3.162',[0]),('5.623',[1]),('10',[2]),('long2',[1,2]),('long3',[0,1,2])]:
                data={k:select(k,mode,L,tt) for k in y if all(('TM',L,t) in y[k] for t in tt)}
                D={k:delta(v) for k,v in data.items()}
                common=dict(mode=mode,strike_km=L,period_set_s=p)
                d=norm(D['fine'])
                rows.append(dict(**common,d_fine=d,d_2d=norm(D['2D']),error=ndtr(-d/2),
                    d_lnrho=norm(D['fine'][:,:,0]),d_phase=norm(D['fine'][:,:,1]),
                    cosine_2d=np.sum(D['fine']*D['2D'])/d/norm(D['2D']),
                    vector_2d_relative=norm(D['fine']-D['2D'])/norm(D['2D'])))
                for src,dst in [('base','fine'),('base','domain'),('base','air'),('fine','refine')]:
                    if dst not in data:continue
                    v=D[src]-D[dst]
                    w=data[src]-data[dst]
                    change.append(dict(**common,initial=src,comparison=dst,d_initial=norm(D[src]),
                        d_comparison=norm(D[dst]),contrast_change=norm(v),relative_change=norm(v)/norm(D[dst]),
                        open_change=norm(w[:,:,0]),floor_change=norm(w[:,:,1])))
    write(f.DATA/'fv3d_summary.csv',rows)
    write(f.DATA/'fv3d_sensitivity.csv',change)
    for r in rows:
        if r['period_set_s']=='long3':print(r)
    for src,dst in [('base','fine'),('base','domain'),('base','air'),('fine','refine')]:
        for mode in ['TE','TM']:
            ss=[s for s in change if s['comparison']==dst and s['mode']==mode and s['period_set_s']=='long3']
            print(mode,src,'vs',dst,'relative',max(v['relative_change'] for v in ss),
                  'abs',max(v['contrast_change'] for v in ss))
if __name__=='__main__':
    comparison()

