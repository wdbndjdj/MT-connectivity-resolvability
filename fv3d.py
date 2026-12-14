"""Finite-strike 3-D MT check. Yee edges, layered Green operator and a volume solve.
Coordinates in km. The full 3-D curl-curl equation is solved on a quarter domain.
See data/fv3d_notes.md for the boundary conditions and accuracy checks.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import gmres, LinearOperator
from scipy.linalg import solve_banded
from design import models, stations

MU = 4.e-7*np.pi
SIG = np.array([.05,1.5])
DATA = Path(__file__).resolve().parent/'data'
IX = np.flatnonzero(stations>0)

def ramp(a,b,step,growth=1.45):
    vals=[a]
    while vals[-1]+1.45*step<b:
        vals.append(vals[-1]+step)
        step*=growth
    vals.append(b)
    return np.array(vals)

def grid(m,length,extent):
    """m edge cells per km inside the target. Geometric tails."""
    if m>2:
        assert m%2==0
        x,y,z=grid(2,length,extent)
        def refine(v):
            jump=m//2
            return np.interp(np.arange((len(v)-1)*jump+1)/jump,np.arange(len(v)),v)
        return refine(x),y if np.isinf(length) else refine(y),refine(z)
    h=1./m
    x=np.r_[np.arange(12*m)/m,ramp(12.,extent,h)]
    air=-ramp(0.,extent,h)[::-1]
    d1=np.r_[np.arange(m)/m, ramp(1.,5.,h,1.45)]
    cover=np.r_[d1,(10.-d1[-2::-1])]
    z=np.r_[air[:-1],cover[:-1],10+np.arange(5*m)/m,ramp(15.,extent,h)]
    if np.isinf(length):
        y=np.array([0.,1.])
    else:
        a=length/2
        center=ramp(0.,a/2,h,1.4)
        y=np.r_[center[:-1],a-center[::-1],ramp(a,extent,h)[1:]]
    return x,y,z

class Axis:
    """Node and edge operators on a nonuniform primal mesh.
    A mirror retaining a node has zero normal derivative; a dropped node is odd.
    """
    def __init__(self,q,keep0,keep1):
        self.q=q
        self.d=np.diff(q)
        assert np.all(self.d>0)
        choose=np.ones(len(q),bool)
        choose[0]=keep0
        choose[-1]=keep1
        self.choose=choose
        self.n=q[choose]
        self.e=(q[1:]+q[:-1])/2
        self.h=((np.r_[0,self.d]+np.r_[self.d,0])/2)[choose]
        self.D=np.diff(np.eye(len(q)),axis=0)[:,choose]/self.d[:,None]
        self.Da=self.D.T*self.d/self.h[:,None]
        # Cell-to-node averages use the volumes of adjoining half cells.
        self.av=abs(self.D.T)*self.d**2/(2*self.h[:,None])

    def modes(self):
        d=self.d**.5
        h=self.h**.5
        u,k,vh=np.linalg.svd(d[:,None]*self.D/h,full_matrices=True)
        size=max(len(d),len(h))
        self.k=np.pad(k,(0,size-len(k)))
        u=np.pad(u,((0,0),(0,size-len(d))))
        v=np.pad(vh.T,((0,0),(0,size-len(h))))
        # 0 for node, 1 for directed edge. Shapes (physical, mode).
        self.it=(v/h[:,None],u/d[:,None])
        self.ft=(v*h[:,None],u*d[:,None])

def solve_primary(z,a,sigma):
    """Discrete 1-D incident Ex or Ey. Top amplitude normalised at the ground."""
    d=z.d
    diag=1/d[:-1]+1/d[1:]+a*z.h*(z.av@sigma)
    off=-1/d[1:-1]
    ab=np.vstack([np.r_[0,off],diag,np.r_[off,0]])
    rhs=np.zeros_like(diag)
    rhs[0]=1/d[0]
    p=solve_banded((1,1),ab,rhs)
    g=np.searchsorted(z.n,0.)
    p/=p[g]
    return p

def impedance_reference(T):
    """Continuous 10 km, 100 ohm m cover over a 300 ohm m half-space."""
    a=2j*np.pi*MU/T
    z0=np.sqrt(a*300.)
    q=np.sqrt(a*100.)
    t=np.tanh(10000.*np.sqrt(a/100.))
    return q*(z0+q*t)/(q+z0*t)

def obs(Z,T):
    return np.stack([np.log(abs(Z)**2*T/(2*np.pi*MU)),np.angle(Z,deg=True)],axis=-1)

def vecmag(fields):
    return np.sqrt(sum(np.vdot(f,f).real for f in fields))

class Maxwell:
    def __init__(self,mode,T,m,length,extent=120.,air=1.e-8):
        self.mode=mode
        self.channel=j=0 if mode=='TM' else 1
        self.T=T
        self.a=a=2j*np.pi*MU*1.e6/T
        x,y,z=grid(m,length,extent)
        self.length=length
        self.x=x=Axis(x,j!=0,False)
        self.y=y=Axis(y,j!=1,np.isinf(length) and j!=1)
        self.z=z=Axis(z,False,False)
        x.modes()
        y.modes()
        self.g=g=np.searchsorted(z.n,0.)
        self.air=air
        self.sigma_z=sz=np.where(z.e<0,air,np.where(z.e<10,1/100,1/300))
        self.sigma_h=sh=z.av@sz
        self.p=p=solve_primary(z,a,sz)
        cp=(p[g]-p[g-1])/z.d[g]+.5*z.d[g]*a*air*p[g]
        self.Cp=cp
        self.Zp=-a/1000*p[g]/cp
        self.kx=kx=x.k[None,:]
        self.ky=ky=y.k[:,None]
        self.k2=k2=kx*kx+ky*ky
        k=np.sqrt(k2)
        self.cx=np.divide(kx,k,out=np.ones_like(k),where=k!=0)
        self.cy=np.divide(ky,k,out=np.zeros_like(k),where=k!=0)
        self.invzz=1/(k2+a*sz[:,None,None])
        self.kz=k*self.invzz
        # The two vertical systems are longitudinal (L) and transverse (T).
        lf=(a*sz/z.d)[:,None,None]*self.invzz
        tf=np.broadcast_to((1/z.d)[:,None,None],lf.shape)
        c=np.stack((lf,tf),axis=1)
        diag=c[1:]+c[:-1]+(z.h*a*sh)[:,None,None,None]
        diag[:,1]+=z.h[:,None,None]*k2
        off=c[1:-1].copy()
        self.elim=el=np.empty_like(off)
        for i in range(len(off)):
            el[i]=off[i]/diag[i]
            diag[i+1]-=el[i]*off[i]
        self.idiag=1/diag
        # The anomalous currents are supported only in [10,15]. Condense
        # the lower half-space for this interval when GMRES needs only G_II.
        self.u0=l=np.searchsorted(z.n,10.)
        self.u1=r=np.searchsorted(z.n,15.)+1
        d=self.idiag[-1].copy()
        for k in range(len(self.elim)-1,r-2,-1):
            d=self.idiag[k]+self.elim[k]**2*d
        self.core_inv=self.idiag[l:r].copy()
        self.core_inv[-1]=d
        self.vols=(z.h[:,None,None]*y.h[None,:,None]*x.d,
                   z.h[:,None,None]*y.d[None,:,None]*x.h,
                   z.d[:,None,None]*y.h[None,:,None]*x.h)
        self.shape=tuple(v.shape for v in self.vols)

    def local(self,B):
        # Same inverse as green, restricted to the anomaly-bearing depth levels.
        # B is already cropped in z below.
        x,y,z=self.x,self.y,self.z
        a,b=self.u0,self.u1
        bx,by,bz=[y.ft[j==1].T@v@x.ft[j==0] for j,v in enumerate(B)]
        cx,cy=self.cx,self.cy
        rhs=np.stack((cx*bx+cy*by,-cy*bx+cx*by),axis=1)
        rhs*=z.h[a:b,None,None,None]
        kz=self.kz[a+1:b]
        v=kz*bz
        rhs[1:,0]+=v
        rhs[:-1,0]-=v
        el=self.elim[a:b-1]
        for i in range(len(el)):
            rhs[i+1]+=el[i]*rhs[i]
        rhs*=self.core_inv
        for i in range(len(el)-1,-1,-1):
            rhs[i]+=el[i]*rhs[i+1]
        L,t=rhs[:,0],rhs[:,1]
        ex=cx*L-cy*t
        ey=cy*L+cx*t
        ez=bz*self.invzz[a+1:b]+kz*np.diff(L,axis=0)/z.d[a+1:b,None,None]
        return [y.it[j==1]@v@x.it[j==0].T for j,v in enumerate((ex,ey,ez))]

    def green(self,B,surface=False):
        """Exact discrete layered inverse for arbitrary edge loads B, including
        vertical currents. Arrays are in (z,y,x) order.
        """
        x,y,z=self.x,self.y,self.z
        bx,by,bz=[y.ft[j==1].T@v@x.ft[j==0] for j,v in enumerate(B)]
        cx,cy=self.cx,self.cy
        rhs=np.stack((cx*bx+cy*by,-cy*bx+cx*by),axis=1)
        rhs*=z.h[:,None,None,None]
        v=self.kz*bz
        rhs[:,0]+=v[:-1]-v[1:]
        for i,el in enumerate(self.elim):
            rhs[i+1]+=el*rhs[i]
        rhs*=self.idiag
        for i in range(len(self.elim)-1,-1,-1):
            rhs[i]+=self.elim[i]*rhs[i+1]
        L,t=rhs[:,0],rhs[:,1]
        ex=cx*L-cy*t
        ey=cy*L+cx*t
        dl=np.diff(L,axis=0)
        ez=bz*self.invzz
        ez[0]+=self.kz[0]*L[0]/z.d[0]
        ez[-1]-=self.kz[-1]*L[-1]/z.d[-1]
        ez[1:-1]+=self.kz[1:-1]*dl/z.d[1:-1,None,None]
        def invert(v,j):
            return y.it[j==1]@v@x.it[j==0].T
        E=[invert(v,j) for j,v in enumerate((ex,ey,ez))]
        if not surface: return E
        j,g=self.channel,self.g
        h=z.d[g]
        e=(ex,ey)[j]
        hor=(-cy,cx)[j]*self.k2*t[g]
        # Tangential curl on the air side, continued half a cell to z=0.
        c=(e[g]-e[g-1])/h-(self.kx,self.ky)[j]*ez[g]
        c+=.5*h*(self.a*self.air*e[g]+hor)
        C=invert(c,j)+self.Cp
        ep=E[j][g]+self.p[g]
        def line(v):
            if j==0:
                return np.interp(stations[IX],x.e,v[0])
            v0=v[0]
            if len(y.e)>1:
                v0=v0+(v0-v[1])*y.e[0]**2/(y.e[1]**2-y.e[0]**2)
            return np.interp(stations[IX],x.n,v0)
        Z=-self.a/1000*line(ep)/line(C)
        return E,Z

    def physical(self,E):
        """Independent residual of the original 3-D difference equation,
        using physical-space curls and dual-cell weights (no modal basis)."""
        x,y,z=self.x,self.y,self.z
        def dz(v):
            return (z.D@v.reshape(len(z.n),-1)).reshape((len(z.e),)+v.shape[1:])
        def da(v):
            return (z.Da@v.reshape(len(z.e),-1)).reshape((len(z.n),)+v.shape[1:])
        ex,ey,ez=E
        cx=y.D@ez-dz(ey)
        cy=dz(ex)-ez@x.D.T
        cz=ey@x.D.T-y.D@ex
        return [da(cy)-y.Da@cz+self.a*self.sigma_h[:,None,None]*ex,
                cz@x.Da.T-da(cx)+self.a*self.sigma_h[:,None,None]*ey,
                y.Da@cx-cy@x.Da.T+self.a*self.sigma_z[:,None,None]*ez]

    def delta(self,i):
        s=models[i]
        x,y,z=self.x,self.y,self.z
        assert i in (0,13) and s['rho']==1.
        strip=(z.e>14)&(z.e<15)&(i==13)
        d0=(x.e>1)&(x.e<7)
        b=np.where(strip[:,None],x.e<6,d0)
        band=(z.e>10)&(z.e<15)
        A=(b & band[:,None])*(1.-1/300)
        assert abs(z.d@A@x.d-30*(1.-1/300))<1.e-9
        strike=(y.e<self.length/2).astype(float)
        if np.isfinite(self.length): assert abs(strike@y.d-self.length/2)<1.e-9
        return [(z.av@A)[:,None,:]*(y.av@strike)[None,:,None],
                (z.av@A@x.av.T)[:,None,:]*strike[None,:,None],
                (A@x.av.T)[:,None,:]*(y.av@strike)[None,:,None]]

    def solve(self,i,rtol=1.e-8,save_field=False):
        start=time.perf_counter()
        delta=self.delta(i)
        j=self.channel
        # Compress to edges containing any anomalous conductivity.
        idx=[np.flatnonzero(v) for v in delta]
        vol=[v.ravel()[ix] for v,ix in zip(self.vols,idx)]
        ds=[d.ravel()[ix] for d,ix in zip(delta,idx)]
        left=[np.sqrt(d*v) for d,v in zip(ds,vol)]
        right=[-self.a*np.sqrt(d/v) for d,v in zip(ds,vol)]
        cols=np.cumsum([0]+list(map(len,idx)))
        def collect(E):
            return np.concatenate([w*v.ravel()[ix] for w,v,ix in zip(left,E,idx)])
        def load(u):
            B=[]
            for k,shape in enumerate(self.shape):
                v=np.zeros(shape,complex)
                v.ravel()[idx[k]]=right[k]*u[cols[k]:cols[k+1]]
                B.append(v)
            return B
        sub=[slice(self.u0,self.u1),slice(self.u0,self.u1),slice(self.u0+1,self.u1)]
        shapes=[v[s].shape for v,s in zip(delta,sub)]
        ixloc=[np.flatnonzero(v[s]) for v,s in zip(delta,sub)]
        assert [len(ix) for ix in ixloc]==[len(ix) for ix in idx]
        def matvec(u):
            B=[]
            for k,shape in enumerate(shapes):
                v=np.zeros(shape,complex)
                v.ravel()[ixloc[k]]=right[k]*u[cols[k]:cols[k+1]]
                B.append(v)
            E=self.local(B)
            return u-np.concatenate([w*v.ravel()[ix] for w,v,ix in zip(left,E,ixloc)])
        Ep=[np.zeros(sh,complex) for sh in self.shape]
        Ep[j][:]=self.p[:,None,None]
        b=collect(Ep)
        A=LinearOperator((len(b),)*2,matvec=matvec,dtype=complex)
        hist=[]
        u,info=gmres(A,b,rtol=rtol,atol=0,restart=70,maxiter=15,callback=hist.append,
                     callback_type='pr_norm')
        assert info==0,(info,hist[-1])
        B=load(u)
        E,Z=self.green(B,True)
        curl=self.physical(E)
        residual=[v+self.a*d*(w+p) for v,d,w,p in zip(curl,delta,E,Ep)]
        primary=[self.a*d*p for d,p in zip(delta,Ep)]
        err=vecmag(residual)/vecmag(primary)
        assert err<1.e-6,err
        if save_field: return E,Z
        return obs(Z,self.T),dict(unknowns=sum(v.size for v in E),active=len(b),
            iterations=len(hist),residual=err,seconds=time.perf_counter()-start)


