"""Worst-case design comparison over every admissible assignment of EDI error profiles.

Run after field.py. Rechecks the assignment dual and feasible tail classifier without
relying on a solver success flag as evidence for either bound.
"""
import field as f
from decision import separator, label, ids
from scipy.optimize import linear_sum_assignment, linprog
from scipy.special import ndtr
import numpy as np


def matching(W):
    """All columns used, rows distinct. Primal witnesses and a repaired feasible dual."""
    m,n=W.shape
    assert m>=n
    i,j=linear_sum_assignment(W,maximize=True)
    witness=i[np.argsort(j)]
    assert len(set(witness))==n
    primal=W[witness,np.arange(n)].sum()
    # Minimize sum(u)+sum(v), u>=0, v unrestricted, u_r+v_k >= W_rk.
    A=np.column_stack([np.repeat(np.eye(m),n,axis=0),np.tile(np.eye(n),(m,1))])
    sol=linprog(np.ones(m+n), A_ub=-A,b_ub=-W.ravel(),
                bounds=[(0,None)]*m+[(None,None)]*n,method='highs')
    assert sol.success
    u=np.maximum(0.,sol.x[:m])
    # Eliminate v analytically. A tiny pad ensures strictly feasible comparisons.
    v=(W-u[:,None]).max(axis=0)+1.e-11
    dual=u.sum()+v.sum()
    slack=u[:,None]+v[None,:]-W
    assert (u>=0.).all() and slack.min()>0 and 0<=dual-primal<1.e-6
    return witness,primal,u,v,dual


def tail(mode,ref,weights):
    """Exhibit one classifier valid independently of the Umatilla profile assignment."""
    order=['TM'] if mode=='TM' else ['TM','TE']
    X=np.column_stack([(ref[m][:,-2:]/f.FLOOR).reshape(len(ids),-1) for m in order])
    a=f.main[label[f.main]==0]
    b=f.main[label[f.main]==1]
    w,_,_=separator(X[a],X[b])
    assert np.linalg.norm(w)>0.
    w/=np.linalg.norm(w)
    left=max(X[a]@w)
    right=min(X[b]@w)
    t=(left+right)/2
    margin=right-left
    assert margin>0.
    score=X[f.main]@w
    signed=np.where(label[f.main]==1,score-t,t-score)
    U=ndtr(-signed.min()/np.linalg.norm(w))
    assert abs(U-ndtr(-margin/2))<1.e-10
    # Linear score uses (Y - mu_M000) / FLOOR over the two nominal periods.
    for k,coefficient in enumerate(w):
        m,l,x,c=np.unravel_index(k,(len(order),2,len(f.stations),2))
        weights.append(dict(mode=mode,channel=order[m],period_s=f.periods[l-2],
                            station_km=f.stations[x],observable=['ln_rho','phase_deg'][c],
                            weight=coefficient))
    return float(t),float(margin),float(U)


def site_scores(case,mode,b,profile,ref,i,j):
    # Each site contributes a nonnegative squared distance. Use the same station file
    # for the two components at that site. The component assignment b is global.
    scores=np.zeros((len(profile),len(f.stations)))
    for m,c in ([('TM',b)] if mode=='TM' else [('TM',b),('TE',1-b)]):
        e=profile[:,c].copy()
        if case=='restore_mid':
            e[:,-4:-2]=0.
        elif case!='primary':
            raise ValueError(case)
        weight=1/np.maximum(f.FLOOR,e[...,None]*f.FACTOR)
        weight[~(e<=.2)]=0.
        scores+=np.einsum('tsc,rtc->rs',(ref[m][j]-ref[m][i])**2,weight**2)
    return scores


def certify():
    names,groups,p=f.map_profiles()
    ref=f.prepare()
    log,weights,edges=[],[],[]
    for mode,(i,j) in [('TM',(54,99)),('Joint',(106,111))]:
        assert i in f.main and j in f.main and label[i]==0 and label[j]==1
        t,margin,U=tail(mode,ref,weights)
        for case in ('restore_mid','primary'):
            for b,tm_component in enumerate(('xy','yx')):
                scores=site_scores(case,mode,b,p,ref,i,j)
                best_file=np.stack([g[np.argmax(scores[g,:],axis=0)] for g in groups])
                W=scores[best_file,np.arange(len(f.stations))]
                witness,primal,u,v,dual=matching(W)
                # Replay a maximizing assignment through the actual masking and whitening path.
                selected=best_file[witness,np.arange(len(f.stations))]
                X=f.transfer(p,selected,b,'TM',case,ref)[0]
                if mode=='Joint':
                    X=np.column_stack([X,f.transfer(p,selected,1-b,'TE',case,ref)[0]])
                assert abs(np.sum((X[i]-X[j])**2)-primal)<1.e-10
                for r,g in enumerate(groups):
                    for k,x in enumerate(f.stations):
                        assert np.all(scores[g,k] <= u[r]+v[k])
                        edges.append(dict(mode=mode,case=case,tm_component=tm_component,
                            group=r,profile_ids='+'.join(names[a] for a in g),station_km=x,
                            maximizing_file=names[best_file[r,k]],W=W[r,k],u=u[r],v=v[k],
                            slack=u[r]+v[k]-W[r,k],selected=int(witness[k]==r)))
                D=np.sqrt(dual)
                L=ndtr(-D/2)
                assert L>U
                log.append(dict(mode=mode,case=case,tm_component=tm_component,
                    hard_open=ids[i],hard_connected=ids[j],
                    primal_d2=primal,dual_d2=dual,duality_gap=dual-primal,
                    D_upper=D,risk_lower=L,tail_threshold=t,tail_margin=margin,
                    tail_risk_upper=U,risk_reduction_lower=L-U,
                    tail_sd_multiplier_boundary=margin/D))
                print(mode,case,tm_component,'L, U, L-U, factor:',L,U,L-U,margin/D)
    f.rows('field_dual.csv',edges)
    f.rows('field_weights.csv',weights)
    f.rows('field_certificate.csv',log)


if __name__=='__main__':
    certify()
