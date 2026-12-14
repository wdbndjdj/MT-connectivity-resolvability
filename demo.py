"""Inspect one synthetic model, always with the nominal complete 17-period survey."""
import argparse
from pathlib import Path
from decision import *
from classify import CoreRule
from cover_test import Cover
from robust import Selective
from scipy.special import expit

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='M143',choices=ids)
    ap.add_argument('--seed',type=int,default=18)
    ap.add_argument('--save',type=Path,help='Optional new .npy file. Never overwrites an existing observation.')
    args=ap.parse_args()
    i=ids.tolist().index(args.model)
    y=np.stack([raw(m)[i] for m in ['TE','TM']])
    rng=np.random.default_rng(args.seed)
    obs=y+rng.standard_normal(y.shape)*[.05,1.5]
    if args.save is not None:
        with args.save.open('xb') as fp:np.save(fp,obs)
    out,flags=Selective().predict(obs)
    est,base,adapt=Cover().score(obs[None])
    forced,rho=CoreRule().classify(obs)
    def name(k):
        return {-1:'unresolved',0:'open',1:'connected'}[int(k)]
    print('True model',ids[i],name(label[i]),'in 48-model library?',bool(i in main))
    print('Joint 48-model forced decision:',name(forced),'resistivity group',rho)
    print('Joint 147-model P(connected): %.6f'%expit(base[0]))
    print('Adjusted 147-model P(connected): %.6f, estimated cover %.3f ohm m'%(expit(adapt[0]),np.exp(est[0])))
    print('Calibrated 147-model report:',name(out[0]),'flags:',{k:bool(v[0]) for k,v in flags.items()})
    print('Single synthetic realization. No population risk follows from this output.')
if __name__=='__main__':run()
