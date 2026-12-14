"""Compute 80 and 120 ohm m cover responses on the original coarse mesh.
Only the eight T>0.1 s periods enter the downstream likelihood.
"""
from forward_tm import mesh, Exterior
from forward_te import solve
from decision import *
from concurrent.futures import ProcessPoolExecutor
def task(args):
    t,c=args
    x,z=mesh(1)
    ext=Exterior(x,z,t,cover=c)
    out=[ext.response(m,j in [0,13,143]) for j,m in enumerate(models)]
    tm,res,direct=zip(*out)
    te=solve(t,96,192,idx,cover=c)
    return np.stack([te,tm],axis=1),np.max(res),np.nanmax(direct)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        results=list(pool.map(task,[(T,c) for c in [80.,120.] for T in periods[9:]]))
    y,res,di=zip(*results)
    A=np.array(y).reshape(2,8,147,2,12,2).transpose(0,2,3,1,4,5)
    print(A.shape,max(res),max(di))
    assert np.isfinite(A).all()
    np.savez_compressed(DATA/'cover_library.npz',y=A,cover=[80.,120.],res=res,direct=di)
