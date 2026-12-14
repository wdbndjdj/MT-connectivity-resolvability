"""Transfer reported Umatilla EDI uncertainty profiles to synthetic 2-D responses.

Default: offline recalculation from field_edi.csv plus the two archived 2-D grids.
--extract: parse the verified source archive, fetching it if needed, then recalculate.
--cache DIR: directory containing edis.zip, default tmp/field. No external ML models.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import re
import urllib.request
import zipfile
from decision import DATA, ROOT, main, raw, rows, periods, stations, bounds, whiten
import numpy as np
from scipy.special import ndtr
from scipy.linalg import solve_triangular

URL = ("https://www.sciencebase.gov/catalog/file/get/60dcb4c5d34e3a6dca21f73d"
       "?f=__disk__73%2Fa7%2F73%2F73a773923f988228d470ece6eb3f011b719d6846")
SHA = "c5d26888a3b19cb6776476807fc3fef92668ac53164c4a06687b7eb2c59f1c0f"
OFFLINE_SHA = {
    'field_files.csv':'aae162484f02b3a87cf8d55c389a2f85219bfb67ef11520546d0a988ac88ac10',
    'field_edi.csv':'e29bc75f4842e03b8c18e885b6487d5d109dd3f384bc285e93b0597c9057ea28'}
SEED = 20261213
DRAWS = 256
TOL = .08
FLOOR = np.array([.05, 1.5])
FACTOR = np.array([2., 180./np.pi])
# SNR cut refers to the original proxy, before sensitivity scaling.
# nominal20 retains the primary mask while assigning pilot uncertainties.
# raw20 has no floor. It is an optimistic sensitivity case.
CASES = {
    'nominal20': (.20, 0., 1.),
    'primary':   (.20, 1., 1.),
    'half':      (.20, .5, 1.),
    'double':    (.20, 2., 1.),
    'raw20':     (.20, 1., 0.),
    'strict10':  (.10, 1., 1.),
    'untrimmed': (np.inf, 1., 1.),
    'stress':    (.20, 1., 1.),
    'restore_mid':  (.20, 1., 1.),
    'restore_tail': (.20, 1., 1.),
}

def digest(b):
    return hashlib.sha256(b).hexdigest()

def read_archive(cache):
    file = cache/'edis.zip'
    if file.is_file():
        data = file.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=210) as r:
            data = r.read()
    if digest(data) != SHA:
        raise ValueError("Different EDI archive. Verify USGS data version.")
    if not file.exists():
        cache.mkdir(exist_ok=True,parents=True)
        file.write_bytes(data)
    return zipfile.ZipFile(io.BytesIO(data))

def extract(cache):
    info, obs = [], []
    with read_archive(cache) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith('.edi')):
            buf = z.read(name)
            s = buf.decode('latin1').replace('\r','')
            def header(k):
                return re.search(r'^[ \t]*'+re.escape(k)+r'[ \t]*=[ \t]*([^\n]+)',s,re.M)[1].strip()
            sid = header("DATAID")
            assert sid == Path(name).stem
            count = int(header("NFREQ"))
            empty = float(header("EMPTY"))
            assert empty == 1.e32
            def block(k):
                # Specifically for the SEG 1.0 ASCII files in this archive.
                found = re.findall(r'^>'+re.escape(k)+r'[ \t]+[^\n]*//[ \t]*(\d+)\s*\n([^>]+)',s,re.M)
                assert len(found)==1 and int(found[0][0])==count
                values=np.array([float(t) for t in found[0][1].split()])
                assert len(values)==count
                return values
            freq=block("FREQ")
            rot=block("ZROT")
            assert np.all(np.diff(freq)<0) and np.all(freq>0) and np.all(rot==rot[0])
            assert header('UNITS')=='millivolts_per_kilometer_per_nanotesla'
            tr = 'transfer_function.'
            info.append(dict(id=sid,member=name,sha256=digest(buf),lat_dms=header('LAT'),
                             lon_dms=header('LON'),acquired=header('ACQDATE'),filedate=header('FILEDATE'),
                             program=header("PROGNAME"),version=header('PROGVERS'),
                             standard=header("STDVERS"),processing=header(tr+"software.name"),
                             coordinates=header(tr+'coordinate_system'),zrot_deg=rot[0],
                             flag=header(tr+'data_quality.flag'),nf=count,
                             min_s=1/freq[0],max_s=1/freq[-1]))
            for c in ('xy','yx'):
                k='Z'+c.upper()
                x,y,v=[block(k+term) for term in ('R','I','.VAR')]
                for j,f in enumerate(freq):
                    obs.append(dict(id=sid,component=c,f_hz=f,real=x[j],imag=y[j],var=v[j]))
    assert len(info)==23 and len({a['id'] for a in info})==23
    rows('field_edi.csv',obs)
    rows('field_files.csv',info)

def table(name):
    with (DATA/name).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))

def quantile(v,q):
    ok=np.asarray(v)[np.isfinite(v)]
    return float(np.quantile(ok,q)) if ok.size else ''

def map_profiles():
    for file,signature in OFFLINE_SHA.items():
        if digest((DATA/file).read_bytes().replace(b'\r\n',b'\n')) != signature:
            raise ValueError("Check offline release table: "+file)
    info=table('field_files.csv')
    names=[m['id'] for m in info]
    coord=[(a['lat_dms'],a['lon_dms']) for a in info]
    groups=[np.flatnonzero([p==c for p in coord]) for c in dict.fromkeys(coord)]
    assert len(names)==len(set(names))==23 and len(groups)==22
    inp=table("field_edi.csv")
    assert len(inp)==2*sum(int(a['nf']) for a in info)
    profile=np.full((len(info),2,len(periods)),np.nan)
    audit, matched, pool = [], [], []
    for i,a in enumerate(info):
        for b,c in enumerate(('xy','yx')):
            temp=[r for r in inp if r['id']==a['id'] and r['component']==c]
            f,yr,yi,v=np.array([[float(r[k]) for k in ('f_hz','real','imag','var')]
                               for r in temp]).T
            assert len(f)==int(a['nf']) and np.all(np.diff(f)<0) and np.all(f>0)
            t=1./f
            u=np.hypot(yr,yi)
            # EMPTY=1e32 also occurs in VAR. A naive ratio gives fictitious precision.
            empty=(np.abs(yr)>=1.e31)|(np.abs(yi)>=1.e31)|(np.abs(v)>=1.e31)
            valid=~empty & np.isfinite(u) & np.isfinite(v) & (v>0) & (u>0)
            e=np.full(len(t),np.nan)
            e[valid]=np.sqrt(v[valid])/u[valid]
            delta=abs(np.log10(t[:,None]/periods[None,:]))
            nearest=delta.argmin(axis=0)
            dist=delta.min(axis=0)
            assert len(np.unique(nearest[dist<=TOL]))==np.sum(dist<=TOL)
            for l,(target,j) in enumerate(zip(periods,nearest)):
                if dist[l]>TOL: status='no_match'
                elif not valid[j]: status='empty' if empty[j] else 'invalid'
                else:
                    status = 'used' if e[j]<=.2 else 'high'
                    profile[i,b,l]=e[j]
                matched.append(dict(id=a['id'],component=c,target_s=target,nearest_s=t[j],
                                    delta_dex=dist[l],status=status,e=profile[i,b,l] if
                                    np.isfinite(profile[i,b,l]) else ''))
            x=profile[i,b]
            audit.append(dict(id=a['id'],component=c,n=len(t),empty=int(empty.sum()),
                          other_bad=int((~valid&~empty).sum()),valid=int(valid.sum()),
                          valid_min_s=t[valid].min(),valid_max_s=t[valid].max(),
                          all_gt20=int(np.sum(e>.2)),matched=int(np.isfinite(x).sum()),
                          used=int(np.sum(x<=.2)),strict=int(np.sum(x<=.1)),used_ge3=int(np.sum(x[-3:]<=.2))))
    for b,c in enumerate(('xy','yx')):
        for l,t in enumerate(periods):
            x=profile[:,b,l]
            retained=x[x<=.2]
            pool.append(dict(component=c,target_s=t,n_finite=int(np.isfinite(x).sum()),
                             n_used=len(retained),n_strict=int(np.sum(x<=.1)),
                             e_q10=quantile(x,.1),e_median=quantile(x,.5),e_q90=quantile(x,.9),
                             used_median=quantile(retained,.5),
                             n_below_025=int(np.sum(x<.025))))
    rows('field_quality.csv',audit)
    rows('field_match.csv',matched)
    rows('field_period.csv',pool)
    print('n records, valid, assigned, included',len(inp),
          sum(z['valid'] for z in audit),int(np.isfinite(profile).sum()),int((profile<=.2).sum()))
    return names,groups,profile

def prepare():
    # Subtract the same response to improve conditioning.  All templates have the same noise.
    ref={}
    for mode in ('TE','TM'):
        y=raw(mode)
        ref[mode]=y-y[0]
        check=bounds((ref[mode]/FLOOR).reshape(len(y),-1),main)
        pilot=bounds(whiten(mode),main)
        assert abs(check['D']-pilot['D'])<1.e-9 and abs(check['margin']-pilot['margin'])<1.e-7
    return ref

def correlated(y,s,keep):
    # Retain the field mask in the covariance. Observation order matches y[:,keep,:].
    t,k=np.nonzero(keep)
    R=.75*np.eye(len(t))+.25*(t[:,None]==t[None,:])
    B=.2**2*(k[:,None]==k[None,:])
    result=[]
    for ch in (0,1):
        K=R*np.outer(s[:,ch],s[:,ch])
        if ch==0:
            K+=B
        result.append(solve_triangular(np.linalg.cholesky(K),y[:,:,ch].T,lower=True).T)
    return np.column_stack(result)

def transfer(profile,group_idx,component,mode,case,ref):
    e=profile[group_idx,component].T.copy()
    if case=='restore_mid':
        e[-4:-2]=0.
    elif case=='restore_tail':
        e[-2:]=0.
    cut,scale,ff=CASES[case]
    keep=np.isfinite(e)&(e<=cut)
    s=np.maximum(scale*e[keep,None]*FACTOR,ff*FLOOR)
    assert np.all(s>0) and np.isfinite(s).all()
    if case=='stress':
        return correlated(ref[mode][:,keep,:],s,keep),int(keep.sum())
    y=ref[mode][:,keep,:]/s
    return y.reshape(len(y),-1),int(keep.sum())

def draws(groups,names):
    rng=np.random.default_rng(SEED)
    allocations=[]
    records=[]
    for j in range(DRAWS):
        sites=rng.choice(len(groups),size=len(stations),replace=False)
        idx=np.array([int(rng.choice(groups[p])) for p in sites])
        assert len(set(idx))==len(stations)==12
        allocations.append(idx)
        records.append(dict(draw=j,**{f'x{int(x):+d}':names[p] for x,p in zip(stations,idx)}))
    rows('field_allocations.csv',records)
    return allocations

def report():
    names,groups,profile=map_profiles()
    ref=prepare()
    for mode in ('TE','TM'):
        keep=np.ones((len(periods),len(stations)),bool)
        y=correlated(ref[mode][:,keep,:],np.tile(FLOOR,(keep.sum(),1)),keep)
        test=whiten(mode,17,'stress')
        assert np.allclose(y,test-test[0],atol=1e-9)
    allocations=draws(groups,names)
    results=[]
    for case in CASES:
        for b,tm_c in enumerate(('xy','yx')):
            for j,idx in enumerate(allocations):
                tm,n_tm=transfer(profile,idx,b,'TM',case,ref)
                te,n_te=transfer(profile,idx,1-b,'TE',case,ref)
                both=np.column_stack([tm,te])
                for mode,x in (('TM',tm),('Joint',both)):
                    m=bounds(x,main)
                    d=np.linalg.norm(x[13]-x[0])
                    results.append(dict(case=case,tm_component=tm_c,draw=j,mode=mode,
                                        n_tm=n_tm,n_te=n_te if mode=='Joint' else 0,
                                        pilot_d=d,pilot_error=ndtr(-d/2),**m))
                    if mode=='TM':
                        prev=m
                    else:
                        assert m['D']>=prev['D']-1.e-9 and m['margin']>=prev['margin']-1.e-7
        print('complete',case,flush=True)
    rows('field_bounds.csv',results)
    compare={(r['case'],r['mode'],r['tm_component'],r['draw']):r for r in results}
    contrasts=[]
    for mode in ('TM','Joint'):
        for case_a,case_b in [('primary','nominal20'),('double','primary'),('primary','half'),
                               ('strict10','primary'),('primary','restore_mid'),
                               ('primary','restore_tail'),('restore_mid','restore_tail'),
                               ('stress','primary')]:
            a,b=[[compare[case,mode,c,j] for c in ('xy','yx') for j in range(DRAWS)]
                 for case in (case_a,case_b)]
            # A positive lower endpoint proves larger worst-case risk under A than B.
            low=np.array([x['lower']-y['linear_upper'] for x,y in zip(a,b)])
            high=np.array([x['linear_upper']-y['lower'] for x,y in zip(a,b)])
            assert np.all(low<=high+1e-10)
            contrasts.append(dict(mode=mode,A=case_a,B=case_b,n=len(a),
                   A_higher=int((low>1e-9).sum()),B_higher=int((high< -1e-9).sum()),
                   low_min=low.min(),low_median=np.median(low),high_median=np.median(high),
                   high_max=high.max()))
    rows('field_contrasts.csv',contrasts)
    summaries=[]
    for case in CASES:
        for mode in ('TM','Joint'):
            for c in ('xy','yx','pooled'):
                records=[r for r in results if r['case']==case and r['mode']==mode and
                         (c=='pooled' or r['tm_component']==c)]
                summary=dict(case=case,mode=mode,tm_component=c,n_allocations=len(records))
                for k in ('pilot_d','pilot_error','D','margin','lower','linear_upper','reject_lower',
                          'reject_upper','n_tm','n_te'):
                    series=np.array([r[k] for r in records])
                    for q in (5,50,95):
                        summary[f'{k}_p{q}']=np.quantile(series,q/100)
                summary['max_hull_gap']=max(r['hull_hi']-r['margin'] for r in records)
                summaries.append(summary)
                if c=='pooled':
                    print(case,mode,'median pair/lo/hi',
                          *(round(summary[k+'_p50'],5) for k in ('pilot_error','lower','linear_upper')))
    rows('field_summary.csv',summaries)
    assert max(r['max_hull_gap'] for r in summaries)<1.e-6

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true',help='Verify and parse USGS EDI archive')
    parser.add_argument('--cache',type=Path,default=ROOT/'tmp'/'field')
    args=parser.parse_args()
    if args.extract: extract(args.cache)
    report()
