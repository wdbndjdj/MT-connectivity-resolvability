"""Basal target, fixed sample count, measurement attribution and interleaved resistivities."""
from decision import *
def eval_labels(x,labels):
    i=np.flatnonzero(labels==0)
    j=np.flatnonzero(labels==1)
    d=cdist(x[i],x[j])
    a,b=np.unravel_index(d.argmin(),d.shape)
    w,g,h=separator(x[i],x[j])
    return dict(i=i[a],j=j[b],D=d[a,b],lower=ndtr(-d[a,b]/2),margin=g,hi=h,upper=ndtr(-max(0,g)/2))
def expanded(mode,coarse=False):
    x=whiten(mode,17,'iid','coarse' if coarse else 'fine')[main]
    p=['TE','TM'] if mode=='Joint' else [mode]
    u=[]
    for k in p:
        f=DATA/('interp_'+k.lower()+('' if coarse else '_fine')+'.npz')
        with np.load(f) as a:
            assert np.array_equal(a['rho'],np.repeat([2,4,5,6,7,8],16))
            u.append((a['y']/[.05,1.5]).reshape(96,-1))
    out=np.vstack([x,np.hstack(u)])
    return out.reshape(9,16,-1)[[0,3,1,4,5,6,7,8,2]].reshape(144,-1)
def run():
    rec=[]
    for mode in ['TE','TM','Joint']:
        x=whiten(mode)
        for t in (10,15,35):
            lab=np.array([int(m['g']==0 or m['seam']<t) for m in models])
            d=eval_labels(x,lab)
            rec.append(dict(mode=mode,target=f'threshold{t}',open=ids[d.pop('i')],connected=ids[d.pop('j')],**d))
        for s,name,target in [(main,'basal',main%49==13),(main[np.isin(main%49,[0,13,14,15])],'basal_only',None),
                       (np.array([0,1,13]),'basal_three',np.array([0,0,1])),
                       (main,'any',None)]:
            d=eval_labels(x[s],label[s] if target is None else target)
            i,j=s[d.pop('i')],s[d.pop('j')]
            rec.append(dict(mode=mode,target=name,open=ids[i],connected=ids[j],**d))
        for name,sel in [('repeated',np.arange(12)),('half',np.arange(0,12,2))]:
            y=x.reshape(len(x),-1,12,2)[:,:,sel].reshape(len(x),-1)
            if name=='repeated':y=y*np.sqrt(2.)
            d=eval_labels(y[main],label[main])
            i,j=main[d.pop('i')],main[d.pop('j')]
            rec.append(dict(mode=mode,target=name,open=ids[i],connected=ids[j],**d))
        for coarse in (True,False):
            y=expanded(mode,coarse)
            d=eval_labels(y,np.tile(label[:16],9))
            key=lambda i:f'R{i//16+1}_G{i%16:02}'
            rec.append(dict(mode=mode,target='dense_coarse' if coarse else 'dense',open=key(d.pop('i')),connected=key(d.pop('j')),**d))
            a=main[label[main]==0]
            b=main[label[main]==1]
            w,g,_=separator(x[a],x[b])
            t=(np.max(x[a]@w)+np.min(x[b]@w))/2
            e=ndtr((1-2*np.tile(label[:16],9))*(y@w-t))
            if not coarse:
                np.savetxt(DATA/f'shift_{mode}.csv',e.reshape(9,16),delimiter=',',header='rows rho 1 to 9, columns templates 0 to 15. Conditional error from fixed core linear rule.')
    rows('controls.csv',rec)
    rec=[]
    for i,j in [(0,13),(13,1),(54,99),(103,99),(103,111),(124,114),(143,111)]:
        for mode in ['TE','TM']:
            c=(raw(mode)[j]-raw(mode)[i])/[.05,1.5]
            for t,T in enumerate(periods):
                d=c[:t+1]
                rec.append(dict(i=ids[i],j=ids[j],mode=mode,T=T,d=np.linalg.norm(d),logrho=np.linalg.norm(d[:,:,0]),
                   phase=np.linalg.norm(d[:,:,1]),local=np.linalg.norm(c[t])))
    rows('attribution.csv',rec)
if __name__=='__main__':run()
