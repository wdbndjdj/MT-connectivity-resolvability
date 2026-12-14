"""Independent repeated tests, shared noise within a template and paired across grids."""
from robust import (Selective, whiten, NTEST, TEST_SEED, DATA, idx, main, primary,
                    label, ids, rows, EPS, threshold)
import numpy as np
from scipy.special import expit
from scipy.stats import beta
from time import perf_counter

SEAM=np.setdiff1d(idx,primary)
PANELS={'all':idx,'core':main,'nonseam':primary,'extensions':np.setdiff1d(primary,main),
        'seam':SEAM,'seam12':idx[(idx%49>=37)&(idx%2==(idx//49+1)%2)],
        'hardest_pair':np.array([111,143])}
assert np.array_equal(PANELS['seam12'],np.concatenate([np.arange(j+37,j+49,2) for j in (0,49,98)]))
FIELDS=['error','abstain','selective_error']


def balanced(sub):
    count=np.bincount(label[sub],minlength=2)
    return 1./(np.count_nonzero(count)*count[label[sub]])


def summary(records,grid,library,method,panel):
    sub=PANELS[panel]
    w=balanced(sub)
    er=np.array([records[i]['error'] for i in sub])
    ab=np.array([records[i]['abstain'] for i in sub])
    count=np.array([records[i]['issued'] for i in sub])
    wrong=np.array([records[i]['wrong'] for i in sub])
    sel=np.divide(wrong,count,where=count>0,out=np.full(len(sub),np.nan))
    def se(p):
        return np.sqrt(w**2@(p*(1.-p))/(NTEST-1))
    im=int(np.argmax(er)); ia=int(np.argmax(ab))
    cond=w@er/(1.-w@ab) if np.any(count>0) else np.nan
    # Delta-method ratio uncertainty using the paired numerator and denominator.
    r=1.-ab
    var=er*(1-er)+cond**2*r*(1-r)-2*cond*er*(1-r)
    cse=np.sqrt(w**2@np.maximum(var,0)/(NTEST-1))/(w@r) if w@r>0 else np.nan
    ic=int(np.nanargmax(sel)) if np.any(count>0) else None
    return dict(test=grid,library=library,method=method,panel=panel,nmodels=len(sub),n=NTEST,
                error=w@er,abstain=w@ab,selective_error=cond,se_error=se(er),se_abstain=se(ab),
                se_selective=cse,worst_error=er[im],worst_error_id=ids[sub[im]],
                worst_abstain=ab[ia],worst_abstain_id=ids[sub[ia]],
                worst_selective_error=sel[ic] if ic is not None else '',
                worst_selective_id=ids[sub[ic]] if ic is not None else '',
                worst_selective_n=count[ic] if ic is not None else '',
                n_never_issued=np.sum(count==0),
                # Family upper covers the maximum for this method/panel alone.
                family95_upper=beta.isf(.05/len(sub),wrong[im]+1,NTEST-wrong[im])
                                if wrong[im]<NTEST else 1.)


def mlp(v,p):
    a=(v-p['u'])/p['sd']
    for n in '012':
        a=a@p['W'+n]+p['b'+n]
        if n!='2':a=np.maximum(a,0.)
    return expit(a.ravel())


def evaluate():
    ref=Selective()
    tic=perf_counter()
    # Joint space of the 147 log-density contrasts and the 3 MLP inputs.
    nets=[]
    for seed in [214,567,978]:
        with np.load(DATA/f'mlp_Joint_{seed}.npz') as f:
            nets.append(dict(f))
    span=np.column_stack([ref.U.T]+[p['V'] for p in nets])
    Q=np.linalg.qr(span,mode='reduced')[0]
    assert np.max(abs(span-Q@(Q.T@span)))<2.e-10
    W=Q.T@ref.U.T
    # Norm outside the projection is a noncentral chi-square. Pair coarse and
    # fine by sharing a 1D normal along that model's orthogonal drift plus the
    # remaining independent central chi-square. No label enters a decision.
    fine=whiten('Joint')
    drift=np.linalg.norm(fine-ref.X,axis=1)
    assert max(drift)<=EPS
    rng=np.random.default_rng(TEST_SEED)
    rec={}
    diag=[]
    for i in idx:
        z=rng.standard_normal((NTEST,len(W)))
        eta=rng.standard_normal(NTEST)
        chi=rng.chisquare(ref.X.shape[1]-len(W)-1,size=NTEST)
        for grid,x in [('coarse',ref.X[i]),('fine',fine[i])]:
            m=x-ref.center
            v=m@Q
            Y=z+v
            score=Y@W-ref.penalty
            norm2=np.einsum('ij,ij->i',Y,Y)+chi+(eta+np.linalg.norm(m-Q@v))**2
            prob=np.mean([mlp(Y@(Q.T@p['V'])+(ref.center-p['center'])@p['V'],p) for p in nets],axis=0)
            pred={f'mlp{int(100*q)}':np.where(prob>q,1,np.where(prob<1-q,0,-1)) for q in [.50,.95,.99]}
            for library in ('full','omit'):
                decisions,flags=ref.rank(score,norm2,library=library,all_rules=True)
                for k,d in pred.items():
                    if library=='full':decisions[k]=d
                    decisions[k+'_safe']=np.where(d==decisions['screened'],d,-1)
                for name,d in decisions.items():
                    wrong=int(np.sum((d>=0)&(d!=label[i])))
                    issued=int(np.sum(d>=0))
                    rec.setdefault((grid,library,name),{})[i]=dict(test=grid,library=library,
                        method=name,id=ids[i],label=label[i],n=NTEST,issued=issued,wrong=wrong,
                        error=wrong/NTEST,abstain=1-issued/NTEST,
                        selective_error=wrong/issued if issued else '')
                assert np.array_equal(decisions['screened']<0,flags['empty']|flags['mixed']|flags['veto'])
                diag.append(dict(test=grid,library=library,id=ids[i],drift=drift[i],
                         **{k:v.mean() for k,v in flags.items()}))
        if i%20==0:print('Evaluated',i+1,'of',len(idx),'seconds',round(perf_counter()-tic,1),flush=True)
    out=[summary(group,*key,panel) for key,group in rec.items() for panel in PANELS]
    rows('robust_models.csv',[r for group in rec.values() for r in group.values()])
    rows('robust_results.csv',out)
    rows('robust_diagnostics.csv',diag)
    for r in out:
        if r['test']=='fine' and r['panel'] in ('all','seam') and r['method'] in ('screened','bayes95','mlp95','analytic','mlp95_safe'):
            print(r['library'],r['panel'],r['method'],*[round(r[k]*100,3) for k in FIELDS+['worst_error']])
    print('Seconds',perf_counter()-tic,flush=True)


if __name__=='__main__':evaluate()
