"""Read-only replication checks for all new numerical claims. NumPy and SciPy."""
from decision import *
import re
from collections import Counter
from scipy.stats import t as stu
from robust import order,Selective
from fv3d_transfer import load_grid, vectors, assess

def table(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def one(tab,**kwargs):
    found=[r for r in tab if all(r[k]==str(v) for k,v in kwargs.items())]
    assert len(found)==1,kwargs
    return found[0]

def same(x,y,t=1.e-7):
    assert abs(float(x)-float(y))<t,(x,y,t)

def verify_field():
    import hashlib,zipfile
    src=DATA/'source/edis.zip'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='c5d26888a3b19cb6776476807fc3fef92668ac53164c4a06687b7eb2c59f1c0f'
    with zipfile.ZipFile(src) as zf:
        for rec in table('field_files'):
            assert hashlib.sha256(zf.read(rec['member'])).hexdigest()==rec['sha256']
    files=table('field_files')
    assert len(files)==23 and len({(s['lat_dms'],s['lon_dms']) for s in files})==22
    data=table('field_edi')
    assert len(data)==1922
    matched=table('field_match')
    assert len(matched)==782 and sum(t['status']=='used' for t in matched)==637
    # Verify transferred weights and dual feasibility directly using the raw records.
    profiles={}
    for f in files:
        for c in ['xy','yx']:
            r=[i for i in data if i['id']==f['id'] and i['component']==c]
            a=np.array([[float(s[k]) for k in ('f_hz','real','imag','var')] for s in r])
            d=abs(np.log10(a[:,0,None]*periods))
            j=d.argmin(0)
            v=a[j]
            err=np.sqrt(v[:,3])/np.hypot(v[:,1],v[:,2])
            err[(np.max(abs(v),axis=1)>=1.e31)|(np.min(d,axis=0)>.08)|(err>.2)]=np.inf
            profiles[f['id'],c]=err
    assert sum(np.isfinite(r).sum() for r in profiles.values())==637
    edges=table('field_dual')
    def node(s,k,mode,component):
        e=profiles[s,component].copy()
        e[-4:-2]=0.
        vel=np.maximum(e[:,None]*[2.,180./np.pi],[.05,1.5])
        x=raw(mode)
        return np.sum(((x[106,:,k]-x[111,:,k])/vel)**2)
    cert=table('field_certificate')
    upper=0.
    for b,c in [('xy','yx'),('yx','xy')]:
        u={};v={}
        e=[r for r in edges if r['mode']=='Joint' and r['case']=='restore_mid' and r['tm_component']==b]
        assert len(e)==264
        for r in e:
            k=list(stations).index(float(r['station_km']))
            a=r['group']
            u[a]=float(r['u']); v[k]=float(r['v'])
            w=max(node(s,k,'TM',b)+node(s,k,'TE',c) for s in r['profile_ids'].split('+'))
            same(w,r['W'],1.e-10)
            assert u[a]>=0 and u[a]+v[k]>=w
        d2=sum(u.values())+sum(v.values())
        same(d2,one(cert,mode='Joint',case='restore_mid',tm_component=b)['dual_d2'],1.e-9)
        upper=max(upper,np.sqrt(d2))
    weights=np.array([float(r['weight']) for r in table('field_weights') if r['mode']=='Joint'])
    y=np.hstack([((raw(m)[main,-2:]-raw(m)[0,-2:])/[.05,1.5]).reshape(48,-1) for m in ['TM','TE']])
    s=y@weights
    gap=(min(s[label[main]==1])-max(s[label[main]==0]))/np.linalg.norm(weights)
    same(gap,2.967565147)
    assert ndtr(-upper/2)-ndtr(-gap/2)>.1611
    bound=table('field_bounds')
    assert len(bound)==10240
    q=[float(r['lower']) for r in bound if r['case']=='primary' and r['mode']=='Joint']
    assert len(q)==512
    same(np.median(q),.36978,6e-6)
    print('PASS field EDI records, matching dual, classifier weights and all-assignment comparison')

def verify_new():
    for kind,n in [('offgrid',32),('confirm',64)]:
        with np.load(DATA/f'{kind}.npz') as f:
            assert f['y'].shape==(2,n*3,2,17,12,2)
            assert np.array_equal(f['label'],np.tile([1,0,0],n))
            assert np.isfinite(f['y']).all() and np.isfinite(f['separate']).all()
            assert len(set(f['ids']))==n*3
            assert np.max(abs(f['y'][0]-f['y'][0,:,:, :,::-1,:]))<1.e-7
    assert max(float(r['joint']) for r in table('offgrid_check'))<.072
    q=table('offgrid_results')
    same(one(q,env='base',method='Bayes147',role='balanced')['error'],.17936,6.e-6)
    same(one(q,env='both',method='Bayes147',role='balanced')['error'],.25880,6.e-6)
    r=table('confirm_models')
    assert len(r)==768
    for metric in ['error','brier','wrong99','nll']:
        for env in ['base','both']:
            def metrics(m):
                xy=[(int(s['block']),s['role'],float(s[metric])) for s in r if s['env']==env and s['method']==m]
                vals=np.zeros(64)
                for j,role,z in xy:vals[j]+=z*(.5 if role=='bridge' else .25)
                return vals
            a,b=metrics('fixed'),metrics('adjusted')
            d=b-a
            row=one(table('confirm_summary'),env=env,group='balanced',metric=metric)
            h=stu.ppf(.975,63)*d.std(ddof=1)/8
            for k,v in zip(['fixed','adjusted','change','lo','hi'],[a.mean(),b.mean(),d.mean(),d.mean()-h,d.mean()+h]):
                same(row[k],v,1.e-10)
            if env=='both' and metric=='error':
                same(a.mean(),.271217,1.e-6)
                same(b.mean(),.182259,1.e-6)
                assert d.mean()+h<-.067
    print('PASS paired cover comparison, 32 off-grid and 64 independent confirmation triplets')

def verify_selective():
    p,k,fail=order()
    assert k==63158 and fail<.001
    model=Selective()
    assert np.max(np.linalg.norm(model.X-whiten('Joint'),axis=1))<.081
    assert len(table('robust_calibration'))==258
    obs=np.stack([raw(m) for m in ('TE','TM')],axis=1)
    pred,_=model.predict(obs)
    assert np.all((pred==-1)|(pred==label))
    z=one(table('robust_results'),test='fine',library='full',method='screened',panel='all')
    same(z['error'],.002036,1.e-6)
    same(z['abstain'],.612732,1.e-6)
    s=one(table('robust_offgrid'),background=0,role='weak_gap',rule='screened')
    same(int(s['wrong'])/int(s['issued']),s['selective_error'])
    print('PASS calibrated threshold order, same-label displacement and selective decisions')

def verify_3d():
    yy=load_grid('fine')
    assert sum(int(t['solves']) for t in table('fv3d_checks'))==228
    assert max(float(t['curl_E_rel']) for t in table('fv3d_direct'))<4.1e-10
    for length,d in [(2.,4.380976),(8.,7.389643),(80.,10.783030)]:
        pair=vectors(yy,'TM',length)
        same(np.linalg.norm(pair[1]-pair[0]),d,1.e-6)
    t=assess(vectors(yy,'TM',np.inf),vectors(yy,'TM',8.)[1],1)
    same(t['wrong99_and_pass95'],.161707523)
    assert t['wrong99']>.99999
    print('PASS 3D signals from receiver tables, direct comparison and transfer integral')
def run():
    verify_field()
    verify_new()
    verify_selective()
    verify_3d()
    tex='\n'.join((ROOT/f).read_text(encoding='utf-8') for f in ['manuscript.tex','validation.tex'])
    cites={s for a in re.findall(r'\\citep(?:\[[^\]]*\])?\{([^}]+)\}',tex) for s in a.split(',')}
    refs={s for f in ['refs.bib','methods.bib','data/field_refs.bib'] for s in re.findall(r'@\w+\{([^,]+),',(ROOT/f).read_text(encoding='utf-8'))}
    # The 23 R2 titles must remain cited; add smooth comparison, phase tensor and data archive.
    added = {'constable1987','degroot1990','caldwell2004','wu2026data'}
    assert len(refs-added)==23 and added<=cites and cites==refs,(len(cites), cites^refs)
    figures=re.findall(r'\\fig\{[.\d]+\}\{([^}]+)\}',tex)
    original = {'geometry','responses','decision','bounds','omission','transfer',
                'selective','confirmation','strike','profiles'}
    expected_figs = original|{'fig_smooth_inv','fig_strike_sweep','fig_tipper_constrained','fig12','fig_umatilla_residuals'}
    assert len(figures)==15 and set(figures)==expected_figs,(len(figures), set(figures)^expected_figs)
    for name in figures:
        assert (ROOT/'figures'/f'{name}.pdf').read_bytes().startswith(b'%PDF-')
    print('PASS all 15 vector figure files and 27 cited references')
if __name__=='__main__':run()
