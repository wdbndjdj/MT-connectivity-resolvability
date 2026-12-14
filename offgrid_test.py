"""Evaluate frozen models on previously unobserved geometries. No model fitting."""
from decision import *
from classify import CoreRule
from scipy.special import logsumexp
import pandas as pd
N=2048
SEED=91301
env=['base','both','cover','offset']
seeds=[214,567,978]
def score(s,sub):
    lab=label[sub]
    cond=s[:,sub]
    return (logsumexp(cond[:,lab==1],axis=1)-np.log(lab.sum())
           -logsumexp(cond[:,lab==0],axis=1)+np.log((1-lab).sum()))
def evaluate(path=DATA/'offgrid.npz',out='offgrid'):
    sim=np.load(path)
    lab=sim['label']
    n=len(lab)
    truth=np.concatenate((sim['y'],sim['separate']),axis=0)
    assert truth.shape==(4,n,2,17,12,2)
    y=(truth/[.05,1.5]).reshape(4,n,-1)
    x=whiten('Joint',17,'iid','coarse')
    rule=CoreRule()
    net=[]
    for seed in seeds:
        with np.load(DATA/f'mlp_Joint_{seed}.npz') as a:net.append(dict(a))
    origin=x[0]
    xc=x-origin
    xf=rule.x[main]-origin
    basis=np.linalg.qr(np.hstack([xc.T,xf.T]+[f['V'] for f in net]),mode='reduced')[0]
    xc=xc@basis
    xf=xf@basis
    inputs=(y-origin)@basis
    rng=np.random.default_rng(SEED)
    summaries=[]
    pairs=[]
    axes=[]
    for key,(o,w,v,G,a,b) in rule.basis.items():
        axes.append((key,basis.T@w,basis.T@v,(o-origin)@w,(o-origin)@v))
        assert np.linalg.norm(basis@(basis.T@w)-w)<1.e-8
    for j in range(n):
        noise=rng.standard_normal((N,basis.shape[1]))
        obs=(inputs[:,j,None,:]+noise).reshape(4*N,-1)
        def loss(name,l):
            signed=(1-2*lab[j])*l.reshape(4,N)
            wrong=signed>0
            for k,z in enumerate(signed):
                binary=name=='minimax'
                summaries.append(dict(env=env[k],id=sim['ids'][j],role=['bridge','gap','seam'][j%3],method=name,
                    error=wrong[k].mean(),wrong99=np.nan if binary else (z>=np.log(99.)).mean(),
                    nll=np.nan if binary else np.logaddexp(0,z).mean(),
                    brier=np.nan if binary else (np.exp(-np.logaddexp(0,-z))**2).mean()))
        c=obs@xc.T-.5*np.sum(xc**2,axis=1)
        loss('Bayes48',score(c,main))
        loss('Bayes147',score(c,idx))
        which=main[np.argmax(obs@xf.T-.5*np.sum(xf**2,axis=1),axis=1)]//49
        val=np.zeros(len(obs))
        for k,(start,w,v,o1,o2) in enumerate(axes):
            take=which==k
            X=obs[take]
            val[take]=X@w-o1-rule.threshold(start,X@v-o2)
        loss('minimax',val)
        for seed,m in zip(seeds,net):
            a=(obs@(basis.T@m['V'])+(origin-m['center'])@m['V']-m['u'])/m['sd']
            for h in '012':
                a=a@m['W'+h]+m['b'+h]
                if h!='2':a=np.maximum(a,0)
            loss(f'net{seed}',a.ravel())
        if j%3:
            for k in range(4):
                v=(y[k,j]-y[k,j-j%3]).reshape(2,-1)
                d=np.linalg.norm(v)
                pairs.append(dict(env=env[k],id=sim['ids'][j],role='gap' if j%3==1 else 'seam',D=d,
                              TE=np.linalg.norm(v[0]),TM=np.linalg.norm(v[1]),oracle_error=ndtr(-d/2)))
    df=pd.DataFrame(summaries)
    df.to_csv(DATA/f'{out}_conditional.csv',index=False)
    rows(f'{out}_pairs.csv',pairs)
    stats=[]
    for (e,m),b in df.groupby(['env','method']):
        for group,s in [('balanced',b),*list(b.groupby('role'))]:
            w=np.where(s.role=='bridge',2.,1.)
            w/=w.sum()
            err=s.error.to_numpy()
            stats.append(dict(env=e,method=m,role=group,nmodels=len(s),draws=N,error=w@err,
                    se_error=np.sqrt((w*w)@(err*(1-err))/(N-1)),
                    wrong99=w@s.wrong99,brier=w@s.brier,nll=w@s.nll,max_sample_error=max(err)))
    pd.DataFrame(stats).to_csv(DATA/f'{out}_results.csv',index=False)
    print(pd.DataFrame(stats).query("role=='balanced'").iloc[:,:9].round(5).to_string(index=False))
if __name__=='__main__':
    evaluate()
    if (DATA/'offgrid_fine.npz').exists():
        evaluate(DATA/'offgrid_fine.npz','offgrid_fine')
