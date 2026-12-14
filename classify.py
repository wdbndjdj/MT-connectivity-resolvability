"""Explicit nonlinear joint rule and cross-grid evaluation for the core.
Supply one .npy array [TE,TM] x period x station x [ln-rhoa, phase (degrees)].
Coordinates, covariance and class definitions must match design.py exactly.
"""
from decision import *
from scipy.integrate import quad
import argparse

class CoreRule:
    def __init__(self,grid='fine'):
        self.grid=grid
        self.x=whiten('Joint',17,'iid',grid)
        with (DATA/'audit_core_rule.csv').open(encoding='utf-8') as f:
            r=next(a for a in csv.DictReader(f) if a['grid']==grid)
        self.o=np.log([float(r['prior_M099']),float(r['prior_M111'])])-np.log(float(r['prior_M103']))
        self.basis={}
        for start in [0,49,98]:
            o=self.x[start+5]
            roof,floor=self.x[start+1]-o,self.x[start+13]-o
            e2=(floor-roof)/np.linalg.norm(floor-roof)
            rem=roof-(roof@e2)*e2
            G=np.linalg.norm(rem)
            self.basis[start]=(o,rem/G,e2,G,roof@e2,floor@e2)
    def threshold(self,start,y):
        o,e1,e2,G,a,b=self.basis[start]
        if start!=98:return G/2
        return G/2-np.logaddexp(self.o[0]+a*y-a*a/2,self.o[1]+b*y-b*b/2)/G
    def classify(self,obs):
        assert obs.shape==(2,17,12,2) and np.all(np.isfinite(obs))
        v=(obs/[.05,1.5]).ravel()
        k=main[np.argmin(np.linalg.norm(self.x[main]-v,axis=1))]
        start=(k//49)*49
        o,e1,e2,*_=self.basis[start]
        return int((v-o)@e1>=self.threshold(start,(v-o)@e2)),models[start]['rho']
    def risks(self,truth):
        for i in main:
            start=49*(i//49)
            o,e1,e2,*_=self.basis[start]
            dx=truth[i]-o
            xi,yi=dx@e1,dx@e2
            def fun(t):
                return np.exp(-t*t/2)/np.sqrt(2*np.pi)*ndtr((1-2*label[i])*(xi-self.threshold(start,yi+t)))
            r,err=quad(fun,-11.,11.,epsabs=1.e-12,epsrel=1.e-12)
            # j can defeat true reference i on noisy Y with shifted mean truth[i].
            u=self.x[main[main//49!=i//49]]-self.x[i]
            d=np.linalg.norm(u,axis=1)
            mis=np.sum(ndtr(u@(truth[i]-self.x[i])/d-d/2))
            yield dict(id=ids[i],within=r,selection=mis,quad_est=err,risk_upper=r+mis+1.e-9)
def run():
    out=[]
    for fit in ['coarse','fine']:
        rule=CoreRule(fit)
        for test in ['coarse','fine']:
            risks=list(rule.risks(whiten('Joint',17,'iid',test)))
            assert all(rule.classify(np.stack([raw(m,test)[i] for m in ['TE','TM']]))[0]==label[i] for i in main)
            print(fit,test,max(r['risk_upper'] for r in risks))
            out.extend(dict(fit=fit,test=test,**v) for v in risks)
    rows('cross_grid.csv',out)
    out=[]
    te,tm=whiten('TE'),whiten('TM')
    for r in [-.6,-.3,0.,.3,.6]:
        obs=np.hstack([te,(tm-r*te)/np.sqrt(1-r*r)])
        out.append(dict(cross_correlation=r,**bounds(obs,main)))
    rows('cross_mode.csv',out)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation',help='Path to a .npy file matching this synthetic experiment')
    args=parser.parse_args()
    if args.observation:
        pred,rho=CoreRule().classify(np.load(args.observation,allow_pickle=False))
        print('Connected' if pred else 'Disconnected', ', selected group (ohm m)',rho)
    else:run()
