"""Cross-grid discrete Bayesian inversion and simulation-based classification.
Train from the coarse mesh only. No test geometry enters the neural features.
Uniform labels, then uniform templates within each label, unless a panel has one label.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from decision import whiten, ids, main, DATA, models, label, idx, rows
import numpy as np
from scipy.special import logsumexp,expit
from sklearn.neural_network import MLPClassifier
from concurrent.futures import ProcessPoolExecutor
import sys
EXT=idx[(idx%49>=16)&(idx%49<37)]
SEAM=idx[idx%49>=37]
END=main[np.isin(main%49,[0,1,2,3,13,14,15])]
MID=np.setdiff1d(main,END)
N=4096
SEEDS=(214,567,978)

def prior(s):
    y=label[s]
    c=np.bincount(y,minlength=2)
    return 1./((c>0).sum()*c[y])
def train(mode,seed):
    x=whiten(mode,17,'iid','coarse')
    center=x[main].mean(0)
    _,s,V=np.linalg.svd(x[main]-center,full_matrices=False)
    V=V[:12].T
    rng=np.random.default_rng(seed)
    chosen=rng.choice(main,size=65536,p=prior(main))
    feat=(x[chosen]-center)@V+rng.standard_normal((len(chosen),V.shape[1]))
    u,sd=feat.mean(0),feat.std(0)
    net=MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='adam',batch_size=256,
        max_iter=100,early_stopping=True,validation_fraction=.125,random_state=seed,
        n_iter_no_change=10,tol=.0001)
    net.fit((feat-u)/sd,label[chosen])
    params=dict(center=center,V=V,u=u,sd=sd,retained=np.sum(s[:12]**2)/np.sum(s**2),epochs=net.n_iter_)
    for n,(W,b) in enumerate(zip(net.coefs_,net.intercepts_)):
        params['W'+str(n)]=W
        params['b'+str(n)]=b
    np.savez_compressed(DATA/f'mlp_{mode}_{seed}.npz',**params)
    assert np.allclose(net.predict_proba((feat[:50]-u)/sd)[:,1],expit(mlp(feat[:50],params)))
    return params
def mlp(feat,p):
    u=(feat-p['u'])/p['sd']
    for k in '012':
        u=u@p['W'+k]+p['b'+k]
        if k!='2': u=np.maximum(u,0.)
    return u.ravel()
def logits(score,s):
    a=score[:,s]+np.log(prior(s))
    return logsumexp(a[:,label[s]==1],axis=1)-logsumexp(a[:,label[s]==0],axis=1)
def measure(logit,y):
    signed=logit*(1-2*y)
    p=expit(signed)
    return np.column_stack([(signed>0).astype(float),p*p,np.logaddexp(0,signed),
                            (signed>=np.log(99.)).astype(float),p])
def experiment(mode):
    p=[train(mode,s) for s in SEEDS]
    print(mode, [(int(k['epochs']),float(k['retained'])) for k in p],flush=True)
    xc=whiten(mode,17,'iid','coarse')
    xf=whiten(mode)
    # Exact Gaussian scores need only the span of the coarse catalogue.
    # The QR basis includes the MLP axes so all methods see identical test noise.
    V=p[0]['V']
    center=p[0]['center']
    Q=np.linalg.qr(np.column_stack([V,(xc-center).T]),mode='reduced')[0]
    mc=(xc-center)@Q
    mf=(xf-center)@Q
    assert np.max(np.abs(mc@Q.T-(xc-center)))<1.e-9
    penalty=np.sum(mc**2,axis=1)/2
    rng=np.random.default_rng(12345+['TE','TM','Joint'].index(mode))
    rec={}
    bins={}
    for i in idx:
        X=mf[i]+rng.standard_normal((N,Q.shape[1]))
        score=X@mc.T-penalty
        val={'core':logits(score,main),'full':logits(score,idx)}
        if i in MID:val['ends']=logits(score,END)
        feat=X@(Q.T@V)
        for seed,q in zip(SEEDS,p):
            val[f'net{seed}']=mlp(feat,q)
        for k,l in val.items():
            m=measure(l,label[i])
            rec[i,k]=(m.mean(0),m.var(0,ddof=1)/N)
            p1=expit(l)
            ib=np.minimum((p1*10).astype(int),9)
            bins[i,k]=np.stack([np.bincount(ib,weights=v,minlength=10) for v in
                      (np.ones(N),p1,np.full(N,label[i]))])/N
    fields=['error','brier','nll','wrong99','mean_wrong_prob']
    summary=[]
    reliability=[]
    for name,test in [('core',main),('mid',MID),('geometry',EXT),('seams',SEAM),('all',idx)]:
        for k in ['core','full','ends']+[f'net{s}' for s in SEEDS]:
            if k=='ends' and name!='mid': continue
            w=prior(test)
            cnt,pred,obs=np.einsum('i,ijk->jk',w,np.stack([bins[i,k] for i in test]))
            assert abs(cnt.sum()-1.)<1e-10
            for j in range(10):
                if cnt[j]>0.:
                    reliability.append(dict(mode=mode,panel=name,estimator=k,lower=j/10,mass=cnt[j],prediction=pred[j]/cnt[j],frequency=obs[j]/cnt[j]))
            mean=w@np.array([rec[i,k][0] for i in test])
            se=np.sqrt(w**2@np.array([rec[i,k][1] for i in test]))
            summary.append(dict(mode=mode,panel=name,estimator=k,nmodels=len(test),per_model=N,ece10=np.abs(pred-obs).sum(),
                       **dict(zip(fields,mean)),**{'se_'+f:v for f,v in zip(fields,se)}))
    details=[dict(mode=mode,id=ids[i],estimator=k,**dict(zip(fields,v[0]))) for (i,k),v in rec.items()]
    return summary,details,reliability

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as ex:
        out=list(ex.map(experiment,['TE','TM','Joint']))
    for j,name in enumerate(['probability.csv','conditional.csv','reliability.csv']):
        rows(name,[r for v in out for r in v[j]])
