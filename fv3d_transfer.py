"""Closed pair decisions under dimensionality mismatch and a goodness-of-fit option."""
from fv3d_review import read,write,f,indices,lengths,periods
import csv
import numpy as np
from scipy.special import ndtr,log_ndtr
from scipy.integrate import quad
from scipy.stats import chi2,ncx2

def load_grid(cfg):
    yy,_=read(cfg)
    with (f.DATA/f'fv3d_{cfg}_primary.csv').open(encoding='utf-8') as fp:
        for r in csv.DictReader(fp):
            k=(r['mode'],float(r['strike_km']),int(np.argmin(abs(periods-float(r['period_s'])))))
            yy[k]-=[float(r['lnrho_primary'])-float(r['lnrho_exact']),
                    float(r['phase_primary'])-float(r['phase_exact'])]
    return yy

def baseline():
    yy={}
    for mode,filename,k in [('TM','tm_fine',13),('TE','te_anchor',2)]:
        data=np.load(f.DATA/(filename+'.npz'))
        for t in range(3):
            yy[mode,np.inf,t]=data['y'][[0,k],indices[t]].transpose(1,0,2)
    return yy

def vectors(yy,mode,L):
    return (np.stack([yy[m,L,t] for t in range(3)
            for m in (['TE','TM'] if mode=='Joint' else [mode])])/f.SIG).transpose(2,0,1,3).reshape(2,-1)

def assess(pair,mu,j):
    u=pair[1]-pair[0]
    n=len(u)
    d=np.linalg.norm(u)
    u/=d
    v=mu-pair.mean(axis=0)
    a=v@u
    lam=np.linalg.norm(v-u*a)**2
    h=np.log(99.)/d
    q=chi2.ppf(.95,n)
    # Any-template pass iff the nearest squared distance lies below q.
    # Integrate over the discriminant. Orthogonal residual is independent.
    def integrand(z):
        q0=q-(abs(z)-d/2)**2
        if q0<=0: return 0.
        return np.exp(-.5*(z-a)**2)/np.sqrt(2*np.pi)*ncx2.cdf(q0,n-1,lam)
    def accept(lo,hi):
        l=max(lo,a-12.,-d/2-np.sqrt(q))
        r=min(hi,a+12.,d/2+np.sqrt(q))
        if l>=r:return 0.
        val,err=quad(integrand,l,r,epsabs=2.e-13,epsrel=1.e-10,
            points=[p for p in (0.,-d/2,d/2,a) if l<p<r])
        assert err<1.e-8
        return val
    p=accept(-np.inf,np.inf)
    pw=accept(-np.inf,-h) if j else accept(h,np.inf)
    # Independent sanity check from lower and upper bounds for a union of two balls.
    balls=ncx2.cdf(q,n,np.sum((pair-mu)**2,axis=1))
    assert max(balls)-1.e-9<=p<=min(sum(balls),1.)+1.e-9
    assert -1.e-10<=pw<=min(p,ndtr((1-2*j)*a-h))+1.e-9
    return dict(n=n,template_d=d,projected_mean=a,orthogonal_nc=lam,
                error=ndtr((1-2*j)*a),wrong99=ndtr((1-2*j)*a-h),
                pass95=p,wrong99_and_pass95=pw,complement_wrong99=ndtr(h-(1-2*j)*a),
                log10_pass_upper=log_ndtr(np.sqrt(q)-np.sqrt(lam))/np.log(10.))

def main():
    Y={c:load_grid(c) for c in ['base','fine','domain','air','refine']}
    Y['2D']=baseline()
    rows=[]
    for cfg in ('fine','base','domain','air','refine'):
        for templates in (cfg,'2D'):
            for L in lengths:
                if ('TM',L,0) not in Y[cfg]: continue
                for mode in ('TE','TM','Joint'):
                    pair=vectors(Y[templates],mode,np.inf)
                    actual=vectors(Y[cfg],mode,L)
                    for j in range(2):
                        r=assess(pair,actual[j],j)
                        row=dict(truth_grid=cfg,templates=templates,strike_km=L,mode=mode,
                                 truth=['open','floor'][j],**r)
                        rows.append(row)
                        if cfg==templates=='fine' and L==8.: print(row)
    write(f.DATA/'fv3d_transfer.csv',rows)

if __name__=='__main__':main()


