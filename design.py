"""Frozen synthetic design. Coordinates in km, resistivities in ohm m."""
import csv
import numpy as np
from pathlib import Path
periods=10.**(np.arange(-12,5)/4)
stations=np.arange(-11.,12.,2.)
models=[]
def add(z=14.,h=1.,g=0.,style="trim",seam=300.,group="main"):
    i=len(models)
    models.append(dict(id=f"M{i:03d}",z=float(z),h=float(h),g=float(g),rho=rho,
                       style=style,seam=float(seam),group=group,label=int(g==0)))
for rho in (1.,3.,9.):
    add(g=2.,group="open")
    for z in (10.,11.,12.,13.,14.):
        for g in (0.,.5,1.):
            add(z,g=g)
    for z in (10.,12.25,14.5):
        for g in (0.,.5,1.):
            add(z,.5,g,group="thin")
    for style in ("fill","slot"):
        for z in (10.,12.,14.):
            for g in (0.,.5):
                add(z,g=g,style=style,group=style)
    for z in (10.,12.,14.):
        for g in (.5,1.):
            for seam in (12.,30.):
                add(z,g=g,seam=seam,group="seam")
assert len(models)==147
if __name__=="__main__":
    with (Path(__file__).parent/"data/models.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(models[0]))
        w.writeheader()
        w.writerows(models)
    print(len(models),sum(m['label'] for m in models))
