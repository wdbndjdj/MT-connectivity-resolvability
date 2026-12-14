"""Generate all vector figures from the archived forward and inversion data."""
from decision import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import pandas as pd
from audit import veto_bound
from audit_core_rule import load,basis
from scipy.special import ndtr
from forward_te import sections
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
ink='#142f48'
te='#076f89'
tm='#bf510a'
joint='#65449b'
black='#192932'
gray='#526778'
pale='#e1e8ea'
water='#207966'
colors=[te,tm,joint]
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9,
    'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlecolor':ink,
    'axes.edgecolor':'#8a9ca6','axes.labelcolor':black,'axes.linewidth':.65,'axes.spines.top':False,
    'axes.spines.right':False,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'axes.axisbelow':True,
    'xtick.color':gray,'ytick.color':gray,'xtick.major.size':3,'ytick.major.size':3,
    'text.color':black,'grid.color':pale,'grid.linewidth':.65,'legend.fontsize':8.5,'legend.frameon':False,
    'lines.linewidth':1.8,'lines.markersize':4.1,'mathtext.fontset':'dejavusans'})
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',dpi=210,pad_inches=.045)
    plt.close(fig)
def boxes():
    fig,ax=plt.subplots(2,3,figsize=(7.25,3.45),sharex=True,sharey=True)
    fig.subplots_adjust(hspace=.44,wspace=.14,left=.07,right=.99,bottom=.24,top=.91)
    names=['a   Open','b   Roof','c   Floor','d   Residual gap','e   Internal slots','f   Weak seam']
    for a,i,title in zip(ax.flat,[0,1,13,14,35,45],names):
        a.set_title(title,loc='left',pad=5)
        a.set_facecolor('#e9edef')
        z=10.
        for sec,t in sections(models[i]):
            for lo,hi,r in sec:
                for sign in [-1,1]:
                    a.add_patch(Rectangle((lo if sign==1 else -hi,z),hi-lo,t,
                                     facecolor=te if r<10 else '#e7a046',edgecolor='none'))
            z+=t
        a.set(xlim=(-8,8),ylim=(15.3,9.7),xticks=[-6,-3,0,3,6],yticks=[10,12,14,15])
        a.text(.99,1.045,ids[i],transform=a.transAxes,ha='right',va='bottom',color=gray,fontsize=8)
        a.set_aspect('equal',adjustable='box')
    fig.text(.012,.57,'Depth (km)',va='center',rotation=90,fontsize=9)
    fig.text(.53,.133,'Across-strike distance (km)',ha='center')
    fig.legend(handles=[Patch(fc=te,label='Conductor (1 Ω m)'),Patch(fc='#e7a046',label='Seam (12 Ω m)'),
                     Patch(fc='#e9edef',label='Host (300 Ω m)')],loc='lower center',ncol=3,bbox_to_anchor=(.53,-.003))
    save(fig,'geometry')
def response():
    fig,ax=plt.subplots(2,2,figsize=(7.18,4.85),layout='constrained')
    for k,(i,j,title) in enumerate([(0,13,'Open vs floor'),(54,99,'Resistivity ambiguity')]):
        for mode,c,m in [('TE',te,'o'),('TM',tm,'s')]:
            v=raw(mode)[j]-raw(mode)[i]
            d=np.sqrt(np.cumsum(np.sum((v/[.05,1.5])**2,axis=(1,2))))
            ax[0,k].plot(stations,v[-1,:,1],marker=m,c=c,label=mode)
            ax[1,k].semilogx(periods[10:],d[10:],marker=m,c=c)
        ax[0,k].set_title(f'{"ab"[k]}   {title}',loc='left')
        ax[1,k].set_title(f'{"cd"[k]}   {ids[j]} − {ids[i]}',loc='left')
        ax[0,k].set_xticks([-11,-7,-3,0,3,7,11])
        ax[0,k].set_xlabel('Across-strike distance (km)')
        ax[1,k].set_xticks(periods[[10,12,14,16]],labels=['0.316','1','3.16','10'])
        ax[1,k].set_ylim(-.55,12 if k==0 else 20)
        ax[1,k].set_xlabel('Longest period retained (s)')
        ax[1,k].axhline(2*ndtri(.9),lw=1,c=gray,ls='--')
        ax[1,k].text(.35,2*ndtri(.9)+.35,'10% pair error',color=gray,fontsize=8.1)
        for a in ax[:,k]:a.grid(axis='y')
    ax[0,0].legend(loc='upper left')
    ax[0,0].set_ylabel('Phase difference at 10 s (°)')
    ax[1,0].set_ylabel('Cumulative distance  d')
    save(fig,'responses')
def least():
    x,n,l,r=load('fine')
    i,j,k=[list(n).index(u) for u in ['M103','M099','M111']]
    X,Y,g=basis(x,i,j,k)
    m=pd.read_csv(DATA/'audit_core_rule.csv').iloc[-1]
    q=np.linspace(-4,4,601)
    h=g/2-np.logaddexp(np.log(m.prior_M099/m.prior_M103)+m.a*q-m.a**2/2,
                       np.log(m.prior_M111/m.prior_M103)+m.b*q-m.b**2/2)/g
    fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.1),layout='constrained')
    a.fill_betweenx(q,h,6,color='#e2f2f2')
    a.fill_betweenx(q,-4,h,color='#fcefe8')
    a.axvline(g/2,ls='--',lw=1,c=gray)
    a.plot(h,q,c=ink)
    for u in [i,j,k]:
        a.scatter(X[u],Y[u],c=te if l[u] else tm,marker='o' if l[u] else 's',s=38,zorder=3)
        a.text(X[u],Y[u]+.34,n[u],ha='center',fontsize=8.6,fontweight='bold')
        a.add_patch(plt.Circle((X[u],Y[u]),1,fill=False,color=te if l[u] else tm,ls=':',lw=1))
    a.set(xlim=(-1.7,5),ylim=(-3.2,3.55),xlabel='Common contrast  X',ylabel='Roof–floor contrast  Y')
    a.set_title('a   Decision at 9 Ω m',loc='left')
    a.text(3.35,-2.92,'Connected',ha='center',color=te,fontsize=8.6)
    a.text(-.83,-2.92,'Open',ha='center',color=tm,fontsize=8.6)
    b.set_title('b   Conditional error bounds',loc='left')
    cat=pd.read_csv(DATA/'audit_core_models.csv').query("grid=='fine'")
    for t,(rho,color,mark) in enumerate([(1,te,'o'),(3,tm,'s'),(9,joint,'^')]):
        v=cat[cat.rho==rho].upper.to_numpy()*100
        b.scatter(np.arange(16)+.16*(t-1),v,marker=mark,s=21,color=color,label=f'{rho} Ω m')
    b.set_yscale('log')
    b.set(xlim=(-.7,15.7),ylim=(1e-6,13),xticks=[0,3,6,9,12,15],xlabel='Geometry index within group',ylabel='Error bound (%)')
    b.axhline(5,ls='--',lw=1,color=gray)
    b.text(7.5,6.3,'5%',fontsize=8.5,color=gray)
    b.grid(axis='y')
    b.legend(ncol=3,loc='lower center',borderaxespad=.1,columnspacing=.6,handletextpad=.1)
    save(fig,'decision')
def boundsplot():
    d=pd.read_csv(DATA/'bounds.csv').query("grid=='fine'")
    cols=['TE','TM','Joint']
    f,a=plt.subplots(figsize=(7.18,3.8))
    f.subplots_adjust(left=.275,right=.968,bottom=.15,top=.89)
    names=['Two templates','Core, 48','Geometry, 111','All, 147','Core, through 3.16 s','Core, through 5.62 s','Core, shared noise','Core, static shift','Core, both effects']
    keys=[('pair',17,'iid'),('core',17,'iid'),('geometry',17,'iid'),('complete',17,'iid'),
          ('core',15,'iid'),('core',16,'iid'),('core',17,'shared'),('core',17,'static'),('core',17,'stress')]
    for y,(lib,cut,noise) in enumerate(keys):
        for i,k in enumerate(cols):
            r=d[(d['mode']==k)&(d.noise==noise)&(d.cut==cut)&(d.library==lib)].iloc[0]
            yy=y+.236*(i-1)
            lo,hi=r.lower*100,r.linear_upper*100
            if y==1 and k=='Joint':
                lo=hi=pd.read_csv(DATA/'audit_core_rule.csv').iloc[-1].bayes*100
            a.plot([lo,hi],[yy,yy],color=colors[i],lw=2.35,solid_capstyle='round')
            a.plot(lo,yy,['o','s','^'][i],c=colors[i],ms=4.1)
            a.plot(hi,yy,'|',color=colors[i],ms=5)
    a.set_yticks(range(len(keys)),labels=names)
    a.set(xlim=(-.85,51),ylim=(8.55,-.62),xlabel='Worst-case error of the best rule (%)')
    a.axhline(3.5,lw=.9,color='#bbc9d0')
    a.grid(axis='x')
    a.legend(handles=[Line2D([],[],color=c,marker=m,label=k) for c,m,k in zip(colors,'os^',cols)],
             loc='lower center',bbox_to_anchor=(.5,.988),ncol=3)
    save(f,'bounds')
def omitted():
    r=pd.read_csv(DATA/'audit_core.csv').query("mode=='TE' and noise=='iid' and Tmax_s==10").iloc[0]
    s=np.geomspace(.045,1.,115)
    u,v,rho=r.d_roof,r.d_floor,r.cosine
    k=u/(2*s)-s*np.log(99)/u
    e=ndtr(k-rho*v/s)
    q=np.array([veto_bound(a,rho,v/b) for a,b in zip(k,s)])
    f,a=plt.subplots(figsize=(6.96,2.85),layout='constrained')
    for v1,c,l,ls in [(e,tm,'Wrong posterior ≥ 0.99','-'),(q,joint,'Still wrong after best veto','-'),
                    (ndtr(-v/(2*s)),te,'Correct pair, mean error','--')]:
        a.semilogx(s,v1*100,c=c,ls=ls,label=l)
    a.set_xticks([1,.5,.25,.125,.0625],labels=['1','½','¼','⅛','1/16'])
    a.set(xlim=(1,.045),ylim=(-2,104),ylabel='Probability (%)',xlabel='Noise multiplier  s  (decreasing to the right)')
    a.grid(axis='y')
    a.scatter([.25,.25],[95.58,71.395],s=30,c=[tm,joint],edgecolors='white',zorder=3)
    a.text(.236,84,'95.58%',color=tm,ha='left',fontsize=8.7)
    a.text(.243,74,'71.40%',color=joint,ha='left',fontsize=8.7)
    a.legend(loc='upper right',bbox_to_anchor=(1,.77),fontsize=8,facecolor='white',frameon=True,edgecolor='none',framealpha=.92)
    save(f,'omission')
def transfer():
    a=pd.read_csv(DATA/'probability.csv').query("mode=='Joint'")
    f,p=plt.subplots(1,2,figsize=(7.22,3),layout='constrained')
    r=pd.read_csv(DATA/'reliability.csv').query("mode=='Joint' and panel=='all'")
    p[0].plot([0,1],[0,1],ls='--',lw=1,c=gray)
    for key,c,mark,l in [('core',tm,'o','48-model Bayes'),('full',te,'s','147-model Bayes'),('net214',joint,'^','Network, seed 214')]:
        s=r[r.estimator==key]
        p[0].plot(s.prediction,s.frequency,c=c,marker=mark,label=l,lw=1.35)
    p[0].set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Predicted connection probability',ylabel='Observed fraction connected')
    p[0].set_title('a   All 147 models',loc='left')
    p[0].grid()
    p[0].legend(loc='upper left',fontsize=7.6)
    y=0
    for name in ('core','full','net214','net567','net978'):
        row=a[(a.panel=='seams')&(a.estimator==name)].iloc[0]
        p[1].barh(y,row.error*100,color='#c7d8e1',height=.54)
        p[1].barh(y,row.wrong99*100,color=tm,height=.54)
        p[1].text(96,y,f'{row.wrong99*100:.2f}',va='center',fontsize=7.9,ha='left',color=tm)
        y+=1
    p[1].set_yticks(range(5),labels=['Bayes 48','Bayes 147','Net 214','Net 567','Net 978'])
    p[1].set(xlim=(0,119),xticks=[0,25,50,75,100],ylim=(5.1,-.67),xlabel='False connections (%)')
    p[1].set_title('b   36 disconnected seams',loc='left')
    p[1].legend(handles=[Patch(fc='#c7d8e1',label='All errors'),Patch(fc=tm,label='Score ≥ 0.99')],ncol=2,loc='lower center',fontsize=7.7,columnspacing=1.,handlelength=1.1)
    p[1].grid(axis='x')
    save(f,'transfer')
if __name__=='__main__':
    boxes()
    response()
    least()
    boundsplot()
    omitted()
    transfer()
