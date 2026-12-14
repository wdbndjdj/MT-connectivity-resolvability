"""Test the already frozen selective rule outside its synthetic catalogue."""
from robust import Selective,DATA,rows,MAX_RESID
import numpy as np

N=2048
SEED=91301
ROLES=('bridge','host_gap','weak_gap')


def run():
    rule=Selective()
    with np.load(DATA/'offgrid.npz',allow_pickle=False) as f:
        y=f['y']
        label=f['label']
        assert y.shape==(2,96,2,17,12,2) and np.isfinite(y).all()
        assert np.array_equal(label,np.tile([1,0,0],32))
    rng=np.random.default_rng(SEED)
    details=[]
    summary=[]
    for env in range(2):
        for i in range(96):
            truth=(y[env,i]/[.05,1.5]).ravel()
            obs=truth+rng.standard_normal((N,816))
            d,flags=rule.rank(*rule.scores(obs))
            # Keep the unfiltered predictions as an attribution control.
            raw,_=rule.rank(*rule.scores(obs),all_rules=True)
            assert np.array_equal(d,raw['screened'])
            assert np.array_equal(d<0,flags['empty']|flags['mixed']|flags['veto'])
            dr=np.linalg.norm(rule.X-truth,axis=1)
            for name in ('rank','screened'):
                v=raw[name]
                wrong=((v>=0)&(v!=label[i])).sum()
                issued=(v>=0).sum()
                details.append(dict(background=env,id=i,triplet=i//3,role=ROLES[i%3],
                    label=label[i],rule=name,n=N,nearest=int(dr.argmin()),nearest_d=dr.min(),
                    wrong=wrong,issued=issued,error=wrong/N,abstain=1-issued/N,
                    selective_error=wrong/issued if issued else '',
                    **{key:float(a.mean()) for key,a in flags.items()}))
        for role in ROLES:
            for name in ('rank','screened'):
                g=[r for r in details if r['background']==env and r['role']==role and r['rule']==name]
                assert len(g)==32
                n=sum(r['n'] for r in g)
                nw=sum(r['wrong'] for r in g)
                ni=sum(r['issued'] for r in g)
                summary.append(dict(background=env,role=role,rule=name,n=n,wrong=nw,issued=ni,
                    error=nw/n,abstain=1-ni/n,selective_error=nw/ni if ni else '',
                    worst_error=max(r['error'] for r in g),
                    worst_abstain=max(r['abstain'] for r in g),
                    min_distance=min(r['nearest_d'] for r in g),
                    **{k:np.mean([r[k] for r in g]) for k in ['empty','mixed','far','veto']}))
                print(env,role,name,n,nw,ni,flush=True)
    rows('robust_offgrid_models.csv',details)
    rows('robust_offgrid.csv',summary)


if __name__=='__main__':run()
