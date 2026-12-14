"""Independent checks of score inversion and attainable decision rates."""
from robust import Selective,MAX_RESID,rows,EPS,DATA,ALPHA,ids,label,idx,primary,main,whiten,order
import numpy as np
import csv
from scipy.optimize import brentq
from scipy.special import ndtr,ndtri,log_ndtr,logsumexp
from scipy.stats import beta
from scipy.spatial.distance import cdist

def selective(d,e=.05):
    # Maximal equal-weight decision rate subject to error <= e given a decision.
    # Obtain the equal-risk two-tail rule via the posterior error ordering.
    if d<=0: return np.inf,0.,-np.inf
    if ndtr(-d/2)<=e:return 0.,1.,0.
    def f(t):
        return log_ndtr(-t-d/2)-log_ndtr(-t+d/2)-np.log(e/(1-e))
    t=brentq(f,0.,np.log((1-e)/e)/d+1.)
    z=np.logaddexp(log_ndtr(-t+d/2),log_ndtr(-t-d/2))
    assert abs(np.exp(log_ndtr(-t-d/2)-z)-e)<1.e-10
    return t,np.exp(z),z/np.log(10.)

def pair_bounds():
    out=[]
    for grid in ['coarse','fine']:
        X=whiten('Joint',grid=grid)
        for name,S in [('core',main),('omit',primary),('full',idx)]:
            a=S[label[S]==0]; b=S[label[S]==1]
            D=cdist(X[a],X[b])
            i,j=np.unravel_index(np.argmin(D),D.shape)
            for radius in ([0.,EPS] if grid=='coarse' else [0.]):
                d=max(0.,D[i,j]-2*radius)
                r=max(0.,ndtr(ndtri(.95)-d)-.05)
                for e in [.05,.01]:
                    t,p,lp=selective(d,e)
                    out.append(dict(grid=grid,library=name,open=ids[a[i]],connected=ids[b[j]],
                            d=D[i,j],radius=radius,d_effective=d,
                            min_worst_abstain_unconditional_error05=r,
                            conditional_error_limit=e,threshold=t,maximum_decision_rate=p,
                            log10_maximum_rate=lp))
    rows('robust_tradeoff.csv',out)

def direct_check():
    # Deliberately expensive literal likelihoods on independent raw 816-vectors.
    rule=Selective()
    rng=np.random.default_rng(17608)
    p,k,tail=order()
    assert tail<=.001 and int(rule.f['order'])==k
    assert np.array_equal(rule.X,whiten('Joint',grid='coarse'))
    for library in ['full','omit']:
        S=rule.f[library+'_S']
        pool=rule.X[S]
        T=rule.f[library+'_T']
        A=rule.f[library+'_A']
        data=rule.X + rng.standard_normal(rule.X.shape)
        out,flags=rule.rank(*rule.scores(data),library=library,all_rules=True)
        if library=='omit':
            # All scores for absent models may be corrupted without any effect.
            scores,R=rule.scores(data)
            scores[:,np.setdiff1d(idx,S)]=np.nan
            other,_=rule.rank(scores,R,library,True)
            assert all(np.array_equal(other[key],out[key]) for key in out)
        pred,_=rule.predict(data.reshape(len(data),2,17,12,2)*[.05,1.5],library)
        assert np.array_equal(pred,out['screened'])
        for m,v in enumerate(data):
            ll=-.5*np.sum((pool-v)**2,axis=1)
            opposite=label[S,None]!=label[S][None,:]
            mask=np.where(opposite,ll[None,:],-np.inf)
            for key,keep in [('rank',logsumexp(mask,axis=1)-ll<=T),
                             ('analytic',np.max(mask,axis=1)-ll<=A)]:
                labs=np.unique(label[S][keep])
                decision=labs[0] if labs.size==1 else -1
                assert out[key][m]==decision
            assert flags['far'][m]==(-2*max(ll)>MAX_RESID)
    print('Literal likelihood, missing-column, residual and public API checks passed.')

def independent_test_bound():
    # Trial counts are fixed per model. For a prespecified classifier, the
    # one-sided upper bound for the maximum does not need a multiplicity penalty
    # if one only estimates its maximum. We conservatively cover all templates.
    with (DATA/'robust_models.csv').open(encoding='utf-8',newline='') as f:
        L=list(csv.DictReader(f))
    sets=[('full',idx),('omit',primary)]
    keys=['screened','analytic','mlp95_safe']
    ntests=sum(len(S) for lib,S in sets)*len(keys)
    out=[]
    for lib,S in sets:
        for key in keys:
            subset=[r for r in L if r['test']=='coarse' and r['library']==lib and r['method']==key and r['id'] in ids[S]]
            assert len(subset)==len(S)
            maxr=max(subset,key=lambda r:int(r['wrong']))
            n,x=int(maxr['n']),int(maxr['wrong'])
            ub=beta.isf(.05/ntests,x+1,n-x)
            shifted=ndtr(ndtri(ub)+EPS)
            out.append(dict(library=lib,method=key,n=n,x=x,id=maxr['id'],point=x/n,
                 ntests=ntests,simultaneous95_upper=ub,shifted_upper=shifted,
                 passes=bool(shifted<=ALPHA)))
    rows('robust_independent.csv',out)

if __name__=='__main__':
    pair_bounds()
    direct_check()
    independent_test_bound()
