"""Draw the two new figures from archived receiver risks and inversion outputs.

Both PDFs contain vector cells, lines and embedded text; no screenshot,
generative imagery, interpolated image or external style file is used.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, colors, ticker, patheffects
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
FIG = ROOT/'figures'
INK, SLATE = '#162f46', '#465f71'
TEAL, VIOLET, RUST, GREEN = '#006f80', '#61419b', '#b2490b', '#17705b'
STYLE = {'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'font.size':9.,
         'mathtext.fontset':'dejavusans', 'axes.titlecolor':INK,
         'axes.labelcolor':INK, 'axes.edgecolor':'#7690a1', 'axes.linewidth':.65,
         'axes.titleweight':'bold', 'axes.titlesize':9.5, 'axes.labelsize':9,
         'xtick.color':SLATE, 'ytick.color':SLATE, 'xtick.labelsize':8.,
         'ytick.labelsize':8., 'xtick.major.size':3, 'ytick.major.size':3,
         'text.color':INK, 'legend.frameon':False, 'legend.fontsize':8.,
         'axes.axisbelow':True, 'grid.linewidth':.5, 'grid.color':'#d8e2e6',
         'lines.linewidth':1.65, 'lines.markersize':4.5}


def save(fig, key):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/(key+'.pdf'), bbox_inches='tight', pad_inches=.055,
                metadata={'CreationDate':None, 'ModDate':None, 'Creator':'Matplotlib'})
    plt.close(fig)


def records(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def truth_cells(s):
    """Use exact off-grid corners, including the true width of the weak seam."""
    g, z, h = s['g']/2, s['z'], s['h']
    x = np.unique([0., g, 1., 6.+g, 7., 12.])
    y = np.unique([10., z, z+h, 15., 20.])
    xc, yc = .5*(x[1:]+x[:-1]), .5*(y[1:]+y[:-1])[:, None]
    strip = (yc>z) & (yc<z+h)
    wings = (yc<15) & np.where(strip, (xc>g)&(xc<6.+g), (xc>1)&(xc<7))
    image = np.where(wings, s['rho'], np.where(strip&(xc<g), s['seam'], 300.))
    return x, y, image


def image_panel(ax, x, z, rho, cmap, norm):
    xx, rr = np.r_[-x[:0:-1], x], np.c_[rho[:, ::-1], rho]
    mesh = ax.pcolormesh(xx, z, rr, shading='flat', norm=norm, cmap=cmap,
                         rasterized=False, edgecolors='face', linewidth=.42)
    # Mark actual cell faces instead of visually connecting threshold crossings
    # by linear interpolation. Show the top boundary only up to the plot frame.
    mask = rr < 10.
    edges = []
    for i, j in zip(*np.nonzero(mask[:, :-1]!=mask[:, 1:])):
        edges.append([(xx[j+1], z[i]), (xx[j+1], z[i+1])])
    for i, j in zip(*np.nonzero(mask[:-1]!=mask[1:])):
        edges.append([(xx[j], z[i+1]), (xx[j+1], z[i+1])])
    line = LineCollection(edges, colors='#132934', linewidths=.85)
    line.set_path_effects([patheffects.Stroke(linewidth=1.7,foreground='white'),
                           patheffects.Normal()])
    ax.add_collection(line)
    ax.set(xlim=(-8.,8.), ylim=(16.5,10.), yticks=[10,12,14,16], xticks=[-6,-3,0,3,6])
    return mesh


@plt.rc_context(STYLE)
def smooth():
    from smooth_inversion_compare import inputs, CASES
    meta = inputs()[2]
    table = records('smooth_summary')
    # Lightness and hue both change across the declared 10 ohm m cut.
    cmap = colors.LinearSegmentedColormap.from_list('earth', [
        (0.,'#063551'),(.24,'#07758e'),(.385,'#69bdc3'),(.4037,'#cdeae0'),
        (.43,'#f4e6bc'),(.69,'#dc9553'),(1.,'#92512f')],N=512)
    norm = colors.LogNorm(1.,300.)
    fig = plt.figure(figsize=(7.2,6.15))
    gs = fig.add_gridspec(3,3, left=.078, right=.978, top=.92, bottom=.215,
                          wspace=.17, hspace=.55, width_ratios=(1,1,.53))
    titles = ['M143  ·  weak seam', 'M111  ·  basal bridge', 'B03_1  ·  host gap']
    for i, (s, key, row) in enumerate(zip(meta, CASES, table)):
        assert row['case']==key
        a, b, c = [fig.add_subplot(gs[i,j]) for j in range(3)]
        with np.load(DATA/f'smooth_{key}.npz') as result:
            x, z = result['x_edges'], result['z_edges']
            rho = np.exp(result['log_rho']).reshape(len(z)-1, len(x)-1)
        x0, z0, rho0 = truth_cells(s)
        image_panel(a,x0,z0,rho0,cmap,norm)
        mesh = image_panel(b,x,z,rho,cmap,norm)
        a.set_title(f'{"adg"[i]}   {titles[i]}', loc='left', pad=5, fontsize=8.8)
        b.set_title(f'{"beh"[i]}   WRMS {float(row["wrms"]):.4f}', loc='left', pad=5, fontsize=8.8)
        b.text(.975, .925, row['image'].capitalize(), transform=b.transAxes, va='top',
               ha='right', color=INK, fontsize=7.7,
               bbox=dict(facecolor='white', edgecolor='none', alpha=.95, pad=1.7))
        c.set_title(f'{"cfi"[i]}   Centre', loc='left', pad=5, fontsize=8.8)
        c.axvline(10., color=SLATE, lw=1., ls=':', zorder=1)
        c.stairs(rho0[:,0],z0,baseline=None,orientation='horizontal',color=RUST,lw=1.55)
        c.stairs(rho[:,0],z,baseline=None,orientation='horizontal',color=TEAL,lw=1.65)
        c.set(xscale='log', xlim=(.8,440), ylim=(16.5,10), yticks=[10,12,14,16])
        c.set_xticks([1,10,100],labels=['1','10','100'])
        c.xaxis.set_minor_locator(ticker.NullLocator())
        c.grid(axis='y')
        a.set_ylabel('Depth (km)')
        for ax in (a,b,c):
            ax.tick_params(top=True, right=True, direction='in')
        for ax in (b,c):
            ax.tick_params(labelleft=False)
        if i==2:
            a.set_xlabel('Distance (km)')
            b.set_xlabel('Distance (km)')
            c.set_xlabel('ρ (Ω m)')
    fig.text(.078,.974,'True section',fontsize=10.6,fontweight='bold',ha='left')
    fig.text(.412,.974,'Smooth inversion',fontsize=10.6,fontweight='bold',ha='left')
    fig.text(.794,.974,'At x = 0',fontsize=10.6,fontweight='bold',ha='left')
    cb = fig.colorbar(mesh,cax=fig.add_axes([.084,.085,.584,.022]),orientation='horizontal')
    # Matplotlib normally rasterizes a colour bar with many bins.
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(0.25)
    cb.set_ticks([1.,3.,10.,30.,100.,300.],labels=['1','3','10','30','100','300'])
    cb.ax.xaxis.set_minor_locator(ticker.NullLocator())
    cb.ax.axvline(10.,c=INK,lw=1.3)
    cb.set_label('Resistivity (Ω m)',labelpad=2.)
    fig.legend(handles=[Line2D([],[],color=RUST,label='True centre'),
                        Line2D([],[],color=TEAL,label='Smooth centre'),
                        Line2D([],[],color=SLATE,ls=':',label='10 Ω m cut')],
               loc='center left',bbox_to_anchor=(.718,.075),handlelength=2.,fontsize=8.)
    save(fig,'fig_smooth_inv')


@plt.rc_context(STYLE)
def strike():
    table = records('strike_summary')
    def data(mode, source='2D', grid='fine'):
        return [r for r in table if (r['mode'],r['templates'],r['grid'])==(mode,source,grid)
                and np.isfinite(float(r['aspect']))]
    def values(q,k):
        return np.array([float(r[k]) for r in q])
    j, t = data('Joint'), data('TM')
    aspect = values(j,'aspect')
    fig, grid = plt.subplots(2,2,figsize=(7.18,5.1),sharex=True,layout='constrained')
    a, b, c, d = grid.flat
    def line(ax, tab, field, title, color, marker, style='-'):
        ax.plot(aspect, 100*values(tab,field),color=color,marker=marker,ls=style,
                label=title,ms=4.1,mew=.85,mec=color,mfc='white' if marker=='s' else color)
    for ax in grid.flat:
        ax.set_xscale('log')
        ax.set_xticks([.1,.2,.4,1,2,4,8],labels=['0.1','0.2','0.4','1','2','4','8'])
        ax.set_xlim(.088,9.25)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis='y')
        ax.tick_params(top=True, right=True, direction='in')
    line(a,t,'forced_error','TM-like',RUST,'s')
    line(a,j,'forced_error','Joint',VIOLET,'o')
    line(a,j,'matched_error','Known length',TEAL,'^','--')
    a.set(ylim=(-2,54),yticks=[0,10,20,30,40,50],ylabel='Balanced error (%)')
    a.set_title('a   Forced 2-D decisions',loc='left')
    a.legend(loc='upper right',borderpad=.12,handlelength=1.65)
    line(b,j,'bridge_error','Missed bridge',VIOLET,'o')
    line(b,j,'open_error','False bridge',TEAL,'s','--')
    b.set(ylim=(-4,106),yticks=[0,25,50,75,100],ylabel='Error by truth (%)')
    b.set_title('b   Joint data',loc='left')
    b.legend(loc='upper right',borderpad=.1,handlelength=1.65)
    line(c,t,'abstain','TM-like',RUST,'s')
    line(c,j,'abstain','Joint',VIOLET,'o')
    c.set(ylim=(-4,106),yticks=[0,25,50,75,100],ylabel='Withheld (%)')
    c.set_title('c   Residual screen',loc='left')
    c.legend(loc='center left',borderpad=.12,handlelength=1.65)
    line(d,t,'wrong_and_issued','TM-like',RUST,'s')
    line(d,j,'wrong_and_issued','Joint',VIOLET,'o')
    d.set_ylabel('Wrong and issued (%)')
    d.set_title('d   After screening',loc='left')
    d.legend(loc='upper right',borderpad=.1,handlelength=1.65)
    for ax in (c,d):
        ax.set_xlabel('Strike half-length / top depth')
    save(fig,'fig_strike_sweep')


if __name__ == '__main__':
    smooth()
    strike()
