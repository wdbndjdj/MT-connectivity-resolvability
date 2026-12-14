"""Draw the dimensional, field-profile and holdout tests from data tables."""
from figures import *
def tbl(n):return pd.read_csv(DATA/f'{n}.csv')
def strike():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.12,3.12),layout='constrained')
    p=tbl('fv3d_fine_stations').query("mode=='TM' and period_s==10")
    for length,c,k,m in [(2.,tm,'2 km','^'),(8.,te,'8 km','s'),(80.,joint,'80 km','o'),(np.inf,ink,'Infinite','')]:
        q=p[p.strike_km==length].sort_values('x_km')
        a.plot(q.x_km,q.delta_phase_deg,c=c,marker=m,ls='--' if m=='' else '-',label=k)
    a.set(xlabel='Across-strike distance (km)',ylabel='Floor minus open phase (°)',xticks=[-11,-7,-3,0,3,7,11])
    a.set_title('a   TM-like channel at 10 s',loc='left')
    a.legend(loc='upper left',fontsize=7.4,handlelength=1.4)
    a.grid(axis='y')
    q=tbl('fv3d_transfer').query("truth_grid=='fine' and templates=='fine' and mode=='TM'")
    b.axvspan(-24,0,color='#fdf0e6')
    b.axvspan(0,10,color='#e8f4f5')
    b.axvline(0,ls='--',c=gray,lw=1.1)
    for i,length in enumerate([2.,8.,80.,np.inf]):
        for key,c,m,of in [('open',tm,'s',-.07),('floor',te,'o',.07)]:
            z=q[(q.strike_km==length)&(q.truth==key)].projected_mean.iloc[0]
            b.errorbar(z,i+of,xerr=1.96,fmt=m,c=c,capsize=2.5,lw=1.3)
    b.set(yticks=range(4),yticklabels=['2 km','8 km','80 km','Infinite'],ylim=(3.55,-1.04),
          xlabel='Score using infinite-strike templates',xlim=(-23,9),xticks=[-20,-15,-10,-5,0,5])
    b.text(-12,-.58,'Reports open',ha='center',c=tm,fontsize=8.)
    b.text(4.5,-.58,'Bridge',ha='center',c=te,fontsize=8.)
    b.set_title('b   Three longest periods',loc='left')
    save(fig,'strike')

def profiles():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.25,3.28),layout='constrained',gridspec_kw={'width_ratios':[1,1.16]})
    for k,c,m in [('xy',te,'o'),('yx',tm,'s')]:
        v=tbl('field_period').query('component==@k')
        a.semilogx(v.target_s,v.n_used,c=c,marker=m,label='Z'+k)
    a.set(ylim=(-1,25),yticks=[0,5,10,15,20,23],xlabel='Period (s)',ylabel='Retained profiles out of 23')
    a.set_xticks([.001,.01,.1,1.,10.],labels=['0.001','0.01','0.1','1','10'])
    a.grid(axis='y')
    a.legend(loc='lower left')
    a.set_title('a   Data retained',loc='left')
    names=['nominal20','primary','stress','restore_mid','restore_tail']
    names2=['Mask only','Transferred','Correlated','Pair A','Pair B']
    src=tbl('field_bounds').query("mode=='Joint'")
    for i,k in enumerate(names):
        d=src[src.case==k]
        for col,c,s,shift in [('lower',te,'o',-.11),('linear_upper',joint,'^',.11)]:
            l,mid,h=np.quantile(d[col],[.05,.5,.95])*100
            b.plot([l,h],[i+shift]*2,c=c,lw=1.3)
            b.scatter(mid,i+shift,c=c,s=24,marker=s)
    b.set(yticks=range(5),yticklabels=names2,xlim=(0,50),ylim=(5.15,-.6),xlabel='Joint worst-case error (%)')
    b.grid(axis='x')
    b.set_title('b   Bounds across assignments',loc='left')
    b.legend(handles=[Line2D([],[],color=c,marker=m,label=k) for c,m,k in
                     [(te,'o','Lower'),(joint,'^','Upper')]],loc='lower center',ncol=2,fontsize=8,columnspacing=1)
    save(fig,'profiles')

def confirm():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.18,3.14),layout='constrained')
    z=tbl('confirm_models').query("env=='both'")
    y=z.pivot(index='block',columns=['method','role'],values='error')
    x=tbl('confirm_design').groupby('block').first().cover
    def agg(m):
        return (2*y[m].bridge+y[m].gap+y[m].seam)/4
    dif=100*(agg('adjusted')-agg('fixed'))
    a.axhline(0,lw=1,c=gray)
    a.scatter(x,dif,color=np.where(dif<=0,te,tm),s=17,alpha=.88,linewidth=0)
    a.set(xlim=(79,121),xticks=[80,90,100,110,120],xlabel='True cover resistivity (Ω m)',ylabel='Change in error (percentage points)')
    a.grid(axis='y')
    a.set_title('a   Paired change by triplet',loc='left')
    t=tbl('confirm_summary').query("env=='both' and metric=='error'").set_index('group').loc[['bridge','gap','seam','balanced']]
    for i,r in enumerate(t.itertuples()):
        b.plot([100*r.fixed,100*r.adjusted],[i,i],lw=1.6,c=gray)
        b.plot(100*r.fixed,i,'s',color=tm,label='Fixed' if i==0 else None,ms=5.4)
        b.plot(100*r.adjusted,i,'o',color=te,label='Adjusted' if i==0 else None,ms=5.1)
    b.set(yticks=range(4),yticklabels=['Bridge','Host gap','Weak seam','Balanced'],xlim=(-2,100),ylim=(4.12,-.59),
          xlabel='Misclassification rate (%)')
    b.grid(axis='x')
    b.legend(loc='lower center',ncol=2,columnspacing=.8,handletextpad=.2)
    b.set_title('b   Consequences by class',loc='left')
    save(fig,'confirmation')
def selective():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.18),layout='constrained')
    z=tbl('robust_results').query("test=='fine' and panel=='all' and library=='full'").set_index('method')
    for ax,x,labelx in [(a,'error','Average wrong reports (%)'),(b,'worst_error','Worst model, wrong reports (%)')]:
        for key,c,k,m,dy in [('bayes95',tm,'Bayes 95','s',0),('bayes99',tm,'Bayes 99','s',-.16),
                            ('screened',te,'Screened','o',0),('analytic',joint,'Analytic','^',.15),
                            ('mlp95_safe',ink,'Net + screen','D',-.03)]:
            r=z.loc[key]
            X,Y=100*r[x],100*r.abstain
            ax.plot(X,Y,m,c=c,ms=5.2)
            ax.annotate(k,(X,Y),xytext=(-5 if (X>.22 if ax is a else X>8) else 5,dy*40),
                        bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.92),
                        color=c,va='center',ha='right' if (X>.22 if ax is a else X>8) else 'left',
                        textcoords='offset points',fontsize=7.6)
        ax.set_ylim(52,70)
        ax.set_xlim((.0,.38) if ax is a else (0,19))
        ax.set_xlabel(labelx)
        ax.grid()
    a.set_title('a   Balanced average',loc='left')
    b.set_title('b   Maximum across models',loc='left')
    a.set_ylabel('Unresolved reports (%)')
    b.axvline(5,color=gray,lw=1.,ls='--')
    save(fig,'selective')
if __name__=='__main__':
    strike()
    profiles()
    confirm()
    selective()
