"""
Experiment 3.6 (revised) — LoS Distribution Insensitivity with all THREE classes.
Uses three-class simulation; plots B1, B2, B3 vs CV for 4 (rho,z) settings.
"""
import numpy as np, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import three_class_blocking
from fast_sim import fast_sim_three_class

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGDIR, exist_ok=True)

TEAL='#20808D'; RUST='#A84B2F'; MAUVE='#944454'

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':12,
    'axes.titlesize':14,'axes.labelsize':13,
    'xtick.labelsize':11,'ytick.labelsize':11,
    'legend.fontsize':9,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight',
})

print("=== EXP 3.6 (three-class): LoS Distribution Insensitivity ===")

n_beds = 15
k1_fix = 2   # fix k1=2
k2_fix = 1   # fix k2=1  (so k1+k2=3 reserved beds total)
mu = 1.0
N_REP = 4
N_ARR = 300_000

# CV of each distribution
cv_exp   = 1.0
cv_erl2  = 1/math.sqrt(2)
cv_erl5  = 1/math.sqrt(5)
cv_wb05  = math.sqrt(math.gamma(1+2/0.5)/math.gamma(1+1/0.5)**2 - 1)
cv_wb2   = math.sqrt(math.gamma(1+2/2.0)/math.gamma(1+1/2.0)**2 - 1)
cv_logn  = 1.5

DISTS = sorted([
    ('exp',      cv_exp,  'Exp\n(CV=1.00)'),
    ('erlang2',  cv_erl2, f'Erlang-2\n(CV={cv_erl2:.2f})'),
    ('erlang5',  cv_erl5, f'Erlang-5\n(CV={cv_erl5:.2f})'),
    ('weibull05',cv_wb05, f'Weibull $\\kappa=0.5$\n(CV={cv_wb05:.2f})'),
    ('weibull2', cv_wb2,  f'Weibull $\\kappa=2$\n(CV={cv_wb2:.2f})'),
    ('lognormal',cv_logn, f'Log-normal\n(CV={cv_logn:.2f})'),
], key=lambda x: x[1])

SETTINGS = [
    (0.6, 1.0, r'$\rho=0.6,\;z=1$'),
    (0.6, 3.0, r'$\rho=0.6,\;z=3$'),
    (0.8, 1.0, r'$\rho=0.8,\;z=1$'),
    (0.8, 3.0, r'$\rho=0.8,\;z=3$'),
]

fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.4))
axes = axes.flatten()
all_rows = []

for ax_i, (rho, z, lbl) in enumerate(SETTINGS):
    ax = axes[ax_i]

    # Arrival rates: (0.50, 0.30, 0.20) split, burstiness boost on lam1/lam2
    total_lam = rho * n_beds * mu
    lam1 = 0.50 * total_lam * (1 + 0.08*(z-1))
    lam2 = 0.30 * total_lam * (1 + 0.04*(z-1))
    lam3 = 0.20 * total_lam
    rho1 = lam1/mu; rho2 = lam2/mu; rho3 = lam3/mu

    # Analytical reference (product-form, independent of LoS distribution)
    B1_a, B2_a, B3_a = three_class_blocking(n_beds, k1_fix, k2_fix, rho1, rho2, rho3)

    cvs = []
    B1ms=[]; B1cis=[]; B2ms=[]; B2cis=[]; B3ms=[]; B3cis=[]

    for dist, cv, dlbl in DISTS:
        los_cv_arg = cv if dist == 'lognormal' else 1.0
        b1rs=[]; b2rs=[]; b3rs=[]
        for rep in range(N_REP):
            seed_val = ax_i*1000 + rep*50 + int(cv*100)
            Bs = fast_sim_three_class(
                n_beds, k1_fix, k2_fix,
                lam1, lam2, lam3, mu, mu, mu,
                los_dist=dist, los_cv=los_cv_arg,
                n_arrivals=N_ARR, seed=seed_val)
            b1rs.append(Bs[0]); b2rs.append(Bs[1]); b3rs.append(Bs[2])

        B1ms.append(np.mean(b1rs)); B1cis.append(1.96*np.std(b1rs)/np.sqrt(N_REP))
        B2ms.append(np.mean(b2rs)); B2cis.append(1.96*np.std(b2rs)/np.sqrt(N_REP))
        B3ms.append(np.mean(b3rs)); B3cis.append(1.96*np.std(b3rs)/np.sqrt(N_REP))
        cvs.append(cv)

        all_rows.append({
            'Setting': lbl.replace('$','').replace('\\;',', '),
            'Distribution': dlbl.replace('\n',' '),
            'CV': f'{cv:.3f}',
            'B1_anal': f'{B1_a:.5f}', 'B1_sim': f'{np.mean(b1rs):.5f}',
            'B1_pass': abs(B1_a - np.mean(b1rs)) < 0.01,
            'B2_anal': f'{B2_a:.5f}', 'B2_sim': f'{np.mean(b2rs):.5f}',
            'B2_pass': abs(B2_a - np.mean(b2rs)) < 0.01,
            'B3_anal': f'{B3_a:.5f}', 'B3_sim': f'{np.mean(b3rs):.5f}',
            'B3_pass': abs(B3_a - np.mean(b3rs)) < 0.01,
        })

    cvs  = np.array(cvs)
    B1ms = np.array(B1ms); B1cis = np.array(B1cis)
    B2ms = np.array(B2ms); B2cis = np.array(B2cis)
    B3ms = np.array(B3ms); B3cis = np.array(B3cis)

    # Analytical reference lines
    ax.axhline(B1_a, color=TEAL, lw=2.0, ls='--',
               label=f'Analytical $B_1={B1_a:.4f}$', zorder=4)
    ax.axhline(B2_a, color=RUST, lw=2.0, ls='--',
               label=f'Analytical $B_2={B2_a:.4f}$', zorder=4)
    ax.axhline(B3_a, color=MAUVE, lw=2.0, ls='--',
               label=f'Analytical $B_3={B3_a:.4f}$', zorder=4)

    # ±1% insensitivity bands
    for val, col in [(B1_a, TEAL), (B2_a, RUST), (B3_a, MAUVE)]:
        band = max(val * 0.01, 0.0002)
        ax.axhspan(val - band, val + band, alpha=0.07, color=col)

    # Simulation points
    ax.errorbar(cvs, B1ms, yerr=B1cis, fmt='o', color=TEAL,
                ms=6, capsize=4, lw=1.4, label='Sim $B_1$', zorder=3)
    ax.errorbar(cvs, B2ms, yerr=B2cis, fmt='s', color=RUST,
                ms=6, capsize=4, lw=1.4, label='Sim $B_2$', zorder=3)
    ax.errorbar(cvs, B3ms, yerr=B3cis, fmt='^', color=MAUVE,
                ms=6, capsize=4, lw=1.4, label='Sim $B_3$', zorder=3)

    axins = inset_axes(ax, width="43%", height="37%", loc="center right",
                       borderpad=1.0)
    for val, col in [(B1_a, TEAL), (B2_a, RUST), (B3_a, MAUVE)]:
        band = max(val * 0.01, 0.0002)
        axins.axhspan(val - band, val + band, alpha=0.08, color=col)
    axins.axhline(B1_a, color=TEAL, lw=1.7, ls='--', zorder=4)
    axins.axhline(B2_a, color=RUST, lw=1.7, ls='--', zorder=4)
    axins.axhline(B3_a, color=MAUVE, lw=1.7, ls='--', zorder=4)
    axins.errorbar(cvs, B1ms, yerr=B1cis, fmt='o', color=TEAL,
                   ms=4.8, capsize=3, lw=1.1, zorder=3)
    axins.errorbar(cvs, B2ms, yerr=B2cis, fmt='s', color=RUST,
                   ms=4.8, capsize=3, lw=1.1, zorder=3)
    axins.errorbar(cvs, B3ms, yerr=B3cis, fmt='^', color=MAUVE,
                   ms=4.8, capsize=3, lw=1.1, zorder=3)
    ymin = min(B1_a, B2_a, B3_a, B1ms.min(), B2ms.min(), B3ms.min())
    ymax = max(B1_a, B2_a, B3_a, B1ms.max(), B2ms.max(), B3ms.max())
    pad = max((ymax - ymin) * 0.45, max(B1_a, B2_a, B3_a) * 0.025, 0.001)
    axins.set_xlim(cvs.min() - 0.05, cvs.max() + 0.05)
    axins.set_ylim(max(0, ymin - pad), ymax + pad)
    axins.grid(True, alpha=0.25)
    axins.tick_params(labelsize=7, pad=1)
    axins.set_xticks([cvs.min(), 1.0, cvs.max()])
    axins.set_title('Zoomed band', fontsize=8, pad=2)
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.35", lw=0.8)

    ax.set_xlabel('Coefficient of variation (CV) of LoS')
    ax.set_ylabel('Blocking probability')
    ax.set_title(f'{lbl}  ($n={n_beds}$, $k_1={k1_fix}$, $k_2={k2_fix}$)')
    ax.legend(fontsize=8.3, ncol=2); ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)
    ax.set_xticks(cvs)
    ax.set_xticklabels([f'{c:.2f}' for c in cvs], rotation=30, fontsize=8)

    print(f"  {lbl}: B1_a={B1_a:.4f} B2_a={B2_a:.4f} B3_a={B3_a:.4f}")

fig.suptitle('LoS Distribution Insensitivity — All Three Classes\n'
             '(shaded band = $\\pm 1\\%$ of analytical value)',
             fontsize=17, y=1.01)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_los_insensitivity.pdf')
plt.savefig(f'{FIGDIR}/fig_los_insensitivity.png')
plt.close()
print("  → fig_los_insensitivity saved (three-class)")

with open(f'{FIGDIR}/table_los_insensitivity.csv', 'w', newline='') as fh:
    writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

total = len(all_rows)
for col in ['B1_pass','B2_pass','B3_pass']:
    p = sum(1 for row in all_rows if row[col])
    print(f"  {col}: {p}/{total} ({p/total*100:.1f}%)")
print("Done.")
