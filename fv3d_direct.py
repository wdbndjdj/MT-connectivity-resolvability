"""Direct sparse audit. Re-assemble whole-domain curl and material matrices.
The deliberately small box tests the algebra only; it is not used for results.
"""
import fv3d as f
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from fv3d_run import write

def crosscheck(mode,i):
    m=f.Maxwell(mode,10.,1,8.,22.,1.e-8)
    x,y,z=m.x,m.y,m.z
    def op(a,b,c):
        return sp.kron(sp.kron(a,b,format='csr'),c,format='csr')
    xn,yn,zn=[sp.eye(len(q.n)) for q in (x,y,z)]
    xe,ye,ze=[sp.eye(len(q.e)) for q in (x,y,z)]
    C=sp.bmat([[None,-op(z.D,ye,xn),op(ze,y.D,xn)],
               [op(z.D,yn,xe),None,-op(ze,yn,x.D)],
               [-op(zn,y.D,xe),op(zn,ye,x.D),None]],format='csr')
    vf=np.concatenate([v.ravel() for v in (z.d[:,None,None]*y.d[None,:,None]*x.h,
                   z.d[:,None,None]*y.h[None,:,None]*x.d,
                   z.h[:,None,None]*y.d[None,:,None]*x.d)])
    # Separate loop over cells; scatter one quarter of each volume to each
    # parallel edge per component.
    sigma=np.zeros((len(z.d)+1,len(y.d)+1,len(x.d)+1,3))
    volc=sigma.copy()
    bkg=sigma.copy()
    for iz,zz in enumerate(z.e):
        for iy,yy in enumerate(y.e):
            for ix,xx in enumerate(x.e):
                bg=m.air if zz<0 else .01 if zz<10 else 1/300
                body=10<zz<15 and yy<4 and ((xx<6) if (i==13 and zz>14) else (1<xx<7))
                rho_inv=1. if body else bg
                v=x.d[ix]*y.d[iy]*z.d[iz]/4
                for sl in ((slice(iz,iz+2),slice(iy,iy+2),ix,0),
                           (slice(iz,iz+2),iy,slice(ix,ix+2),1),
                           (iz,slice(iy,iy+2),slice(ix,ix+2),2)):
                    sigma[sl]+=rho_inv*v
                    bkg[sl]+=bg*v
                    volc[sl]+=v
    def flatten(w):
        return np.concatenate([v.ravel() for v in (
            w[z.choose,:,:-1,0][:,y.choose],w[z.choose,:-1,:,1][:,:,x.choose],
            w[:-1,:,:,2][:,y.choose][:,:,x.choose])])
    vs=flatten(sigma)
    delta=vs-flatten(bkg)
    ve=flatten(volc)
    assert np.max(abs(ve-np.concatenate([v.ravel() for v in m.vols])))<1.e-10
    Ep=[np.zeros(sh,complex) for sh in m.shape]
    Ep[m.channel][:]=m.p[:,None,None]
    b=-m.a*delta*np.concatenate([w.ravel() for w in Ep])
    A=C.T@sp.diags(vf)@C+sp.diags(m.a*vs)
    e=spsolve(A.tocsc(),b,permc_spec='MMD_AT_PLUS_A',use_umfpack=False)
    E,Z=m.solve(i,rtol=1.e-10,save_field=True)
    v=np.concatenate([w.ravel() for w in E])
    # Restrict the electric check to conductive earth; the air curl matrix
    # is nearly singular in the gradient subspace.
    earth=vs/ve>1.e-4
    norm=np.linalg.norm
    err=norm((e-v)[earth])/norm(e[earth])
    errc=norm(C@(e-v))/norm(C@e)
    assert err<1.e-6 and errc<1.e-6
    return dict(mode=mode,model=f.models[i]['id'],n=len(e),nnz=A.nnz,
        direct_residual=norm(A@e-b)/norm(b),green_residual=norm(A@v-b)/norm(b),
        conductive_E_rel=err,curl_E_rel=errc)

if __name__=='__main__':
    rows=[]
    for mo in ('TM','TE'):
        for i in (0,13):
            row=crosscheck(mo,i)
            rows.append(row)
            print(row,flush=True)
    write(f.DATA/'fv3d_direct.csv',rows)
