"""Paired 2x2 off-catalogue perturbation diagnostic. No fitting on the probes."""
from robust import Selective,DATA,rows
import numpy as np

# Same 2,048 noise draws per geometry across all four interventions. The primary
# off-grid table uses separate draws across its two conditions and seed 91301.
SEED=91302
N=2048


def run():
    rule=Selective()
    with np.load(DATA/'offgrid.npz') as a:
        x=np.stack((a['y'][0],a['separate'][0],a['separate'][1],a['y'][1]))
        label=a['label']
    assert x.shape==(4,96,2,17,12,2) and np.array_equal(label,np.tile([1,0,0],32))
    rng=np.random.default_rng(SEED)
    outputs=[]
    names=('reference','cover','offset','both')
    flags=('wrong','rejected','far','veto','raw_wrong')
    effects={'cover_change':[-1,1,0,0],'offset_change':[-1,0,1,0],'both_change':[-1,0,0,1],
             'interaction':[1,-1,-1,1]}
    for j,role in enumerate(['bridge','host_gap','weak_gap']):
        tab=np.zeros((4,32,N,len(flags)),dtype=np.int8)
        for k in range(32):
            z=rng.standard_normal((N,816))
            i=3*k+j
            for b in range(4):
                obs=(x[b,i]/[.05,1.5]).ravel()+z
                pred,f=rule.rank(*rule.scores(obs),all_rules=True)
                d=pred['screened']
                w=pred['rank']
                tab[b,k]=np.column_stack(((d>=0)&(d!=label[i]),d<0,f['far'],f['veto'],
                                             (w>=0)&(w!=label[i])))
        for name,v in list(zip(names,np.eye(4)))+list(effects.items()):
            values=np.tensordot(v,tab,axes=1)
            mean=values.mean(axis=(0,1))
            se=np.sqrt(values.var(axis=1,ddof=1).sum(axis=0)/N)/32
            outputs.append(dict(role=role,case=name,blocks=32,replicates=N,
                **dict(zip(flags,mean)),**dict(zip(['se_'+f for f in flags],se))))
            print(role,name,'wrong, reject, raw wrong',mean[0],mean[1],mean[-1],flush=True)
    rows('robust_attribution.csv',outputs)


if __name__=='__main__':run()
