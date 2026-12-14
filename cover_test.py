"""Confirmatory arm using the frozen design in confirmation_plan.md.
Conditional likelihood for the last eight periods with uncertainty in log cover.
Uses physical units at the external interface, whitened units internally.
"""
from decision import *
import pandas as pd
from scipy.stats import t as student
from scipy.special import expit,logsumexp
from scipy.linalg import solve_triangular
N=1024
SEED=60821
SIG=np.array([.05,1.5])
S2=.05**2/(2*9*12)
def odds(scores):
    a,b=scores[:,label==1],scores[:,label==0]
    return logsumexp(a,axis=1)-logsumexp(b,axis=1)+np.log(b.shape[1]/a.shape[1])

class Cover:
    def __init__(self):
        self.full=np.stack([raw(m,'coarse') for m in ['TE','TM']],axis=1)/SIG
        knots=np.load(DATA/'cover_library.npz')
        q=(knots['y']/SIG).reshape(2,len(ids),-1)
        base=self.full[:,:,9:].reshape(len(ids),-1)
        self.origin=base[0]
        t=np.log(knots['cover']/100.)
        a,b=np.linalg.solve(np.c_[t,t**2],(q-base[None]).reshape(2,-1)).reshape(q.shape)
        self.v=np.stack([base-self.origin,a,b])
        for k,tk in enumerate(t):
            assert np.max(abs(base+a*tk+b*tk**2-q[k]))<1.e-10
        self.dot=np.einsum('piv,qiv->pqi',self.v,self.v)
        self.f=self.full.reshape(len(ids),-1)
        self.fc=self.f-self.f[0]
        self.f2=np.sum(self.fc**2,axis=1)/2

    def score(self,obs,check=False):
        assert obs.shape[1:]==(2,17,12,2)
        # Read NO model-specific information from the true parameters.
        t=(obs[:,:,:9,:,0].mean((1,2,3))-np.log(100.))[:,None]
        w=obs/SIG
        y=w[:,:,9:].reshape(len(t),-1)-self.origin
        a0,a1,a2=[y@m.T for m in self.v]
        d=self.dot
        yy=a0+t*a1+t**2*a2
        mm=d[0,0]+2*t*d[0,1]+t**2*(2*d[0,2]+d[1,1])+2*t**3*d[1,2]+t**4*d[2,2]
        vv=d[1,1]+4*t*d[1,2]+4*t**2*d[2,2]
        rv=a1+2*t*a2-(d[0,1]+t*(2*d[0,2]+d[1,1])+3*t*t*d[1,2]+2*t**3*d[2,2])
        z=1+S2*vv
        sc=yy-mm/2+.5*S2*rv**2/z-.5*np.log(z)
        if check:
            # Check several Woodbury scores against the full covariance Cholesky.
            for i,j in [(0,13),(1,142),(3,99)]:
                u=t[i,0]
                mu=self.v[0,j]+self.v[1,j]*u+self.v[2,j]*u*u
                v=self.v[1,j]+2*u*self.v[2,j]
                L=np.linalg.cholesky(np.eye(len(mu))+S2*np.outer(v,v))
                r=solve_triangular(L,y[i]-mu,lower=True)
                ll=.5*(y[i]@y[i]-r@r)-np.log(np.diag(L)).sum()
                assert abs(ll-sc[i,j])<1.e-8
        original=(w.reshape(len(t),-1)-self.f[0])@self.fc.T-self.f2
        return t[:,0]+np.log(100.),odds(original),odds(sc)

def paired(delta):
    x=delta.mean()
    h=student.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
    return x,x-h,x+h

def run():
    a=np.load(DATA/'confirm.npz')
    assert a['y'].shape==(2,192,2,17,12,2)
    labels=a['label']
    assert np.array_equal(labels,np.tile([1,0,0],64))
    design=pd.read_csv(DATA/'confirm_design.csv')
    assert np.array_equal(design.id,a['ids'])
    calc=Cover()
    gen=np.random.default_rng(SEED)
    rs=[]
    for j in range(len(labels)):
        noise=gen.standard_normal((N,2,17,12,2))*SIG
        for k,env in enumerate(['base','both']):
            R=design.cover[j] if k else 100.
            est,v0,v1=calc.score(a['y'][k,j]+noise,check=j==0)
            for method,v in [('fixed',v0),('adjusted',v1)]:
                loss=v*(1-2*labels[j])
                rs.append(dict(env=env,id=a['ids'][j],block=j//3,role=design.role[j],method=method,
                    log_cover_mse=np.mean((est-np.log(R))**2),error=np.mean(loss>0),
                    wrong99=np.mean(loss>=np.log(99)),brier=np.mean(expit(loss)**2),
                    nll=np.logaddexp(0,loss).mean(),n=N))
        if j%32==31:print('evaluation',j+1,flush=True)
    rawdf=pd.DataFrame(rs)
    rawdf.to_csv(DATA/'confirm_models.csv',index=False)
    summaries=[]
    for env,q in rawdf.groupby('env'):
        for name,b in [('balanced',q),*list(q.groupby('role'))]:
            for metric in ['error','wrong99','brier','nll']:
                tab=b.pivot(index='block',columns=['method','role'],values=metric)
                def aggregate(m):
                    z=tab[m]
                    if name=='balanced':
                        return (.5*z.bridge+.25*z.gap+.25*z.seam).to_numpy()
                    return z.iloc[:,0].to_numpy()
                y0,y1=aggregate('fixed'),aggregate('adjusted')
                assert len(y0)==64
                d,lo,hi=paired(y1-y0)
                summaries.append(dict(env=env,group=name,metric=metric,fixed=y0.mean(),adjusted=y1.mean(),
                                      change=d,lo=lo,hi=hi,log_cover_rmse=np.sqrt(b.log_cover_mse.mean())))
    rows('confirm_summary.csv',summaries)
    print(pd.DataFrame(summaries).query("group=='balanced' or metric=='error'").round(6).to_string(index=False))
if __name__=='__main__':run()
