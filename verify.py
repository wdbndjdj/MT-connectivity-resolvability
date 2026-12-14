"""Check published numbers from responses, model labels and statistical outputs.
Read-only. No network. Run with --modal to recompute the independent TM benchmark.
"""
from decision import *
from classify import CoreRule
from audit import compute,galerkin,finite_volume
import argparse,sys,re
from scipy.ndimage import label as components
from forward_tm import mesh,material

def table(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(name,**query):
    a=[r for r in table(name) if all(r[k]==str(v) for k,v in query.items())]
    assert len(a)==1,query
    return a[0]
def near(x,y,tol=1.e-6):
    assert abs(float(x)-y)<=tol,(x,y)
def main_check():
    assert len(models)==147 and len(main)==48 and len(primary)==111
    assert sum(label)==42 and sum(label[main])==15
    for mult in (1,2):
        x,z=mesh(mult)
        for i,m in enumerate(models):
            h=material(x,z,m)<10
            v=np.hstack([h[:,::-1],h])
            assert components(v)[1]==2-label[i]
    for grid in ['fine','coarse']:
        for mode in ['TE','TM']:
            Y=raw(mode,grid)
            assert np.isfinite(Y).all() and np.max(abs(Y-Y[:,:,::-1]))<1.e-7
            suffix='_fine' if grid=='fine' else ''
            with np.load(DATA/('interp_'+mode.lower()+suffix+'.npz')) as a:
                assert a['y'].shape==(96,17,12,2) and np.isfinite(a['y']).all()
                assert np.array_equal(a['rho'],np.repeat([2,4,5,6,7,8],16))
    print('PASS geometry, connectivity and both resolution levels (243 sections)')
    a=np.load(DATA/'te_anchor.npz')['y']
    d=np.linalg.norm((a[2]-a[0])/[.05,1.5])
    near(d,.242308951)
    near(ndtr(-d/2),.451784,5.e-6)
    tri=galerkin('connectivity',10.,'iid')
    for q,ref in zip([a[1]-a[0],a[2]-a[0],a[2]-a[1]],tri):
        near(np.linalg.norm(q/[.05,1.5]),ref,1.e-7)
    r=compute('TE',10.,'iid',tri,.25)
    near(r['open99_given_floor'],.955807887)
    near(r['floor99_unvetoed_sharp'],.713951256)
    near(finite_volume(10.)[1],10.884764,2e-6)
    near(np.linalg.norm(whiten('TM')[13]-whiten('TM')[0]),10.882843,1.e-6)
    near(galerkin('tm_check',10.,'iid')[1],10.755675,2.e-6)
    assert ndtr(-galerkin('tm_check',10.,'iid')[1]/2)<1e-5
    print('PASS anchor distances and omitted-floor 99% probabilities')
    assert len(table('all_pairs'))==3*4410
    for mode,lib,ref in [('TE','core',.491371),('TM','core',.283065),('Joint','core',.042414),
                            ('Joint','geometry',.218245),('Joint','complete',.468983)]:
        result=bounds(whiten(mode),ALL[lib])
        near(result['lower'],ref)
        t=get('bounds',grid='fine',noise='iid',cut=17,mode=mode,library=lib)
        for key in ['D','lower','margin','linear_upper']:near(t[key],result[key],2.e-6)
    j=whiten('Joint')
    s=main[main%49==13]
    o=np.setdiff1d(main,s)
    near(ndtr(-cdist(j[s],j[o]).min()/2),.254037559)
    near(get('controls',mode='Joint',target='basal')['lower'],.254037559)
    print('PASS finite sets, basal target and physical-pair limits')
    for grid,ref in [('coarse',.046492283),('fine',.045663335)]:
        rule=CoreRule(grid)
        risk=list(rule.risks(whiten('Joint',17,'iid',grid)))
        limits=get('audit_core_rule',grid=grid)
        bayes=sum(float(limits['prior_'+z['id']])*z['within'] for z in risk if 'prior_'+z['id'] in limits)
        near(bayes,ref,1.e-7)
        near(max(a['risk_upper'] for a in risk),ref,1.e-7)
        assert float(limits['lower'])<=bayes<=float(limits['upper'])<.05
        assert float(get('audit_dense_rule',grid=grid)['upper'])<.05
    near(max(r['risk_upper'] for r in CoreRule('coarse').risks(j)),.049199445)
    print('PASS joint 48-model nonlinear Bayes and pointwise risks, cross-grid upper bound')
    for mode in ['TE','TM','Joint']:
        for seed in [214,567,978]:
            with np.load(DATA/f'mlp_{mode}_{seed}.npz') as f:
                assert f['W0'].shape==(12,32) and np.isfinite(f['W2']).all()
                assert np.allclose(f['V'].T@f['V'],np.eye(12))
    for est,panel,err,p99 in [('core','core',.005348,.000147),('core','seams',.906074,.755358),
                            ('full','seams',.619446,.000807),('full','all',.138843,.000272)]:
        q=get('probability',mode='Joint',panel=panel,estimator=est)
        near(q['error'],err,1.5e-6)
        near(q['wrong99'],p99,1.5e-6)
        p=[u for u in table('conditional') if u['mode']=='Joint' and u['estimator']==est]
        sub={'core':main,'seams':idx[idx%49>=37],'all':idx}[panel]
        for k in ['error','wrong99','brier','nll']:
            byid={u['id']:float(u[k]) for u in p}
            val=np.mean([np.mean([byid[ids[i]] for i in sub if label[i]==l]) for l in np.unique(label[sub])])
            near(q[k],val,1.e-10)
    print('PASS nine networks, probability-panel weights and conditional errors')
    from verify_r2 import run
    run()
def modal():
    sys.path.insert(0,str(ROOT/'pilot'))
    import tm_check
    tm_check.checks()
    allT=[tm_check.one(t,144,576) for t in periods]
    tri=galerkin('tm_check',10.,'iid')
    for (b,a),ref in zip([('roof','open'),('floor','open'),('floor','roof')],tri):
        d=np.linalg.norm(np.stack([(y[b]-y[a])/[.05,1.5] for y in allT]))
        near(d,ref,1.e-7)
    print('PASS recalculated independent TM cosine solver, 576 modes, all 17 periods')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modal',action='store_true')
    args=parser.parse_args()
    main_check()
    if args.modal:modal()
