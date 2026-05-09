"""
Regenerate Pareto frontier figure with both B1 vs B2 AND B1 vs B3.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import three_class_blocking

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')

TEAL='#20808D'; RUST='#A84B2F'; DARK_TEA='#1B474D'
MAUVE='#944454'; GOLD='#FFC553'; OLIVE='#848456'

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':12,
    'axes.titlesize':15,'axes.labelsize':14,
    'xtick.labelsize':11,'ytick.labelsize':11,
    'legend.fontsize':10,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight',
})

n = 15
def split_rho(rho):
    R=rho*n; return 0.50*R, 0.30*R, 0.20*R

pareto_cfg = [
    (0.55, 1.0, 'solid',  TEAL,  r'$\rho=0.55,\;z=1$'),
    (0.55, 3.0, 'dashed', TEAL,  r'$\rho=0.55,\;z=3$'),
    (0.70, 1.0, 'solid',  RUST,  r'$\rho=0.70,\;z=1$'),
    (0.70, 3.0, 'dashed', RUST,  r'$\rho=0.70,\;z=3$'),
    (0.85, 1.0, 'solid',  MAUVE, r'$\rho=0.85,\;z=1$'),
    (0.85, 3.0, 'dashed', MAUVE, r'$\rho=0.85,\;z=3$'),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

panel_specs = [
    ('Semi-urgent blocking $B_2$', 1, 'Emergency vs Semi-urgent',
     (0.000, 0.022), (0.000, 0.024)),
    ('Elective blocking $B_3$', 2, 'Emergency vs Elective',
     (0.000, 0.022), (0.000, 0.090)),
]

for ax, (ylabel, bidx, title, zoom_xlim, zoom_ylim) in zip(axes, panel_specs):
    series = []
    for rho, z, ls, col, lbl in pareto_cfg:
        bf1=1+0.06*(z-1); bf2=1+0.03*(z-1)
        r1,r2,r3 = split_rho(rho)
        r1e,r2e  = r1*bf1, r2*bf2
        b1s, bxs = [], []
        for k1 in range(0, n//2+1):
            for k2 in range(0, n-k1):
                if k1+k2 > n-1: continue
                B1,B2,B3 = three_class_blocking(n, k1, k2, r1e, r2e, r3)
                if not np.isnan(B1):
                    b1s.append(B1)
                    bxs.append(B2 if bidx==1 else B3)
        idx = np.argsort(b1s)
        xs = np.array(b1s)[idx]
        ys = np.array(bxs)[idx]
        series.append((xs, ys, col, ls))
        ax.plot(xs, ys,
                color=col, linestyle=ls, linewidth=1.8, label=lbl, alpha=0.85)

    ax.set_xlabel('Emergency blocking $B_1$')
    ax.set_ylabel(ylabel)
    ax.set_title(f'Pareto Frontier: {title}')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)

    axins = inset_axes(ax, width="38%", height="38%", loc="lower right",
                       borderpad=1.1)
    for xs, ys, col, ls in series:
        axins.plot(xs, ys, color=col, linestyle=ls, linewidth=2.0, alpha=0.9)
    axins.set_xlim(*zoom_xlim)
    axins.set_ylim(*zoom_ylim)
    axins.grid(True, alpha=0.25)
    axins.tick_params(labelsize=8, pad=1)
    axins.set_title('Zoomed lower-left', fontsize=9, pad=2)
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.35", lw=0.9)

fig.suptitle('Efficiency--Fairness Pareto Frontiers ($n=15$)', fontsize=17)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_pareto_frontier.pdf')
plt.savefig(f'{FIGDIR}/fig_pareto_frontier.png')
plt.close()
print("Saved fig_pareto_frontier (2-panel with B2 and B3)")
