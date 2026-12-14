"""Independent statistical audit of the original three-template experiment.

Run with Python >=3.9. Standard library only. No forward code is imported.
Reads the Galerkin pairwise distances and independently recomputes finite-volume
distances from individual stations. All probabilities are fractions, not percent.
"""
import csv
from pathlib import Path
from math import erfc, exp, fsum, hypot, isclose, log, pi, sqrt
from statistics import NormalDist

BASE = Path(__file__).resolve().parent
ALPHA = .05
Z = NormalDist().inv_cdf(1-ALPHA)
LOG_ODDS = log(99.)
SCALES = (1., .5, .25, .125)
CUTS = (1., sqrt(10.), 10.)


def phi(x):
    return .5*erfc(-x/sqrt(2.))


def close(x, y, tol=1e-10):
    assert isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y)


def read(name):
    with (BASE / 'pilot' / (name+'.csv')).open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def galerkin(file, cutoff, noise):
    rows = [r for r in read(file)
            if r['L']=='144' and r['n']=='576' and r.get('mask','all')=='all'
            and isclose(float(r.get('Tmax',r.get('Tmax_s'))),cutoff)
            and r['noise']==noise]
    assert len(rows)==2
    roof, floor = [next(r for r in rows if r['bridge']==k) for k in ('roof','floor')]
    u, v = float(roof['d']), float(floor['d'])
    w = float(floor['d_roof_floor'])
    r = (u*u + v*v - w*w)/(2*u*v)
    for row, d, t in [(roof,u,v), (floor,v,u)]:
        close(w, float(row['d_roof_floor']))
        close(r, float(row['cos_angle']))
        close(hypot(float(row['d_lnrho']), float(row['d_phase'])), d)
        close(phi(-d/2), float(row['error_min']))
        close(phi(d-Z), float(row['max_power_fpr05']))
        close(phi(-t/2), float(row['transfer_fpr']))
        close(phi(t/2-r*d), float(row['transfer_miss']))
        close((phi(-t/2)+phi(t/2-r*d))/2, float(row['transfer_error']))
    return u, v, w


def finite_volume(cutoff):
    # Mirror the six positive stations. Under iid noise this doubles d^2.
    rows = [r for r in read('tm_fv') if r['m']=='4' and float(r['L_km'])==144
            and float(r['B_km'])==144 and float(r['T_s']) <= cutoff + 1e-12]
    keys = {(float(r['T_s']),float(r['x_km'])) for r in rows}
    assert len(keys)==len(rows)==6*(13+2*CUTS.index(cutoff))
    def dist(a,b):
        return sqrt(2*fsum(((float(r[a+k])-float(r[b+k]))/sigma)**2 for r in rows
                           for k,sigma in [('_lnrho',.05),('_phase_deg',1.5)]))
    return dist('open','roof'), dist('open','floor'), dist('roof','floor')


def bvn(x, y, r, panels=1):
    """Standard bivariate normal CDF by composite Gauss-Legendre quadrature.

    The 16-point rule on panels <= 1/panels. Omits marginal tails outside
    [-12,12] (<4e-33 in absolute probability). Used only as an auxiliary check.
    """
    weights = ((.09501250983763744,.18945061045506850),
               (.28160355077925891,.18260341504492359),
               (.45801677765722739,.16915651939500254),
               (.61787624440264375,.14959598881657673),
               (.75540440835500303,.12462897125553387),
               (.86563120238783174,.09515851168249278),
               (.94457502307323258,.06225352393864789),
               (.98940093499164993,.02715245941175409))
    if min(x,y) <= -12:
        return 0.
    if max(x,y) >= 12:
        return phi(min(x,y))
    q = sqrt(1-r*r)
    n = 1+int((y+12)*panels)
    h = (y+12)/(2*n)
    def f(t):
        return exp(-.5*t*t)*phi((x-r*t)/q)
    return h/sqrt(2*pi)*fsum(w*(f(c-h*u)+f(c+h*u))
                              for c in (-12+(2*j+1)*h for j in range(n))
                              for u,w in weights)


def veto_bound(k, r, dv, alpha=ALPHA):
    """Smallest P_floor(B and no alarm) under P_open(alarm) <= alpha.

    B = {unit-roof score / s <= k}. By NP restricted to B, veto its top
    alpha of null mass in the direction of the floor score. See audit_notes.md.
    """
    if phi(k) <= alpha:
        return 0.
    lo, hi = -12., 12.
    for _ in range(52):
        t = .5*(lo+hi)
        if bvn(k,-t,-r) > alpha:
            lo = t
        else:
            hi = t
    close(bvn(k,-t,-r,2), alpha, 1e-11)
    p = bvn(k-r*dv,t-dv,r)
    close(p, bvn(t-dv,k-r*dv,r,2), 1e-11)
    return p


def reject_bound(d,s):
    return max(0.,phi(Z-d/s)-ALPHA)


def compute(mode, cutoff, noise, triangle, s):
    # u, v, w are lengths. mu_open=0, A=mu_roof, B=mu_floor.
    u, v, w = triangle
    dot = .5*(u*u+v*v-w*w)
    r = dot/(u*v)
    assert -1 < r < 1
    # Closest point B + t(A-B) to 0 on the connected means' chord.
    t = max(0.,min(1.,(v*v-dot)/(w*w)))
    gap = sqrt((1-t)**2*v*v+2*t*(1-t)*dot+t*t*u*u)
    roof = ((1-t)*dot+t*u*u)/gap
    floor = ((1-t)*v*v+t*dot)/gap
    close(gap,min(roof,floor))
    mid = gap/2
    low, high = min(mid,gap-s*Z),max(mid,s*Z)
    def abstain(x):
        # x >= mid here except the null score at x=0. Reflect for stability.
        if x < mid:
            x = gap-x
        return phi((high-x)/s)-phi((low-x)/s)
    upper = reject_bound(gap,s)
    close(max(abstain(x) for x in (0,roof,floor)),upper)
    k = u/(2*s) - s*LOG_ODDS/u
    p99 = phi(k-r*v/s)
    detect = phi(v/s-Z)
    basic = max(0.,p99-detect)
    sharp = veto_bound(k,r,v/s)
    ortho = p99*phi(Z-v*sqrt(1-r*r)/s)
    assert basic-1e-11 <= sharp <= ortho+1e-11
    assert ortho <= p99+1e-11
    return dict(mode=mode, Tmax_s=cutoff, noise=noise, s=s, d_roof=u, d_floor=v,
                d_roof_floor=w, cosine=r, opt_error_floor=phi(-v/(2*s)),
                power_floor_fpr05=detect, margin_omit=u/2-r*v,
                omit_fpr=phi(-u/(2*s)), omit_floor_miss=phi((u/2-r*v)/s),
                omit_half_open_half_floor_error=.5*(phi(-u/(2*s))+phi((u/2-r*v)/s)),
                open99_given_open=phi(k), open99_given_floor=p99,
                floor99_unvetoed_lower=basic, floor99_unvetoed_sharp=sharp,
                floor99_unvetoed_orthogonal=ortho,
                chord_roof_weight=t, hull_gap=gap, nearest_real=min(u,v),
                minmax_abstain_lower=reject_bound(min(u,v),s),
                minmax_abstain_upper=upper, wrong_if_open=phi(-high/s),
                wrong_if_roof=phi((low-roof)/s), wrong_if_floor=phi((low-floor)/s),
                abstain_if_open=abstain(0.), abstain_if_roof=abstain(roof),
                abstain_if_floor=abstain(floor))


def main():
    rows = []
    for cutoff in CUTS:
        for noise in ('iid','both'):
            te = galerkin('connectivity',cutoff,noise)
            tm = galerkin('tm_check',cutoff,noise)
            joint = tuple(hypot(a,b) for a,b in zip(te,tm))
            modes = [('TE',te),('TM',tm),('joint',joint)]
            if noise=='iid':
                modes.append(('TM_FV',finite_volume(cutoff)))
            for mode,triangle in modes:
                for s in SCALES:
                    row = compute(mode,cutoff,noise,triangle,s)
                    assert max(row['wrong_if_'+m] for m in ['open','roof','floor']) <= ALPHA+1e-12
                    assert row['minmax_abstain_lower'] <= row['minmax_abstain_upper']+1e-12
                    rows.append(row)
    assert len(rows)==84
    path = BASE / 'data' / 'audit_core.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Audited {len(rows)} cases. Output in {path}')
    for row in rows:
        if row['noise']=='iid' and row['Tmax_s']==10 and (row['mode']=='TE' or row['s']==1):
            print(row['mode'],row['s'], *(f'{row[k]:.9g}' for k in
                ('opt_error_floor','open99_given_floor','floor99_unvetoed_lower',
                 'floor99_unvetoed_sharp','minmax_abstain_upper')))


if __name__=='__main__':
    main()
