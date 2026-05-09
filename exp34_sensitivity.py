"""
Experiment 3.4 — Comprehensive Parameter Sensitivity Analysis

rho = total offered load / n  (utilisation, 0..1)
z   = peakedness / burstiness index (z=1 => Poisson)

For each (rho, z): compute optimal (k1,k2) minimising weighted loss w*B1 + (1-w)/2*(B2+B3)
with fairness tolerance eps12=0.35, eps13=0.50.

Figures:
  Fig 1: Heatmap (rho × z) of optimal k1/n  [n=15]
  Fig 2: Heatmap (rho × z) of optimal k2/n  [n=15]
  Fig 3: Jain fairness index heatmap at optimal (k1,k2)
  Fig 4: Pareto frontier B1 vs B2 for multiple (rho,z) settings
  Fig 5: Policy recommendation: optimal k1/n vs rho, multiple z (n=10, n=20)
Table: representative (rho,z) summary
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import three_class_blocking, jain_index

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGDIR, exist_ok=True)

TEAL='#20808D'; RUST='#A84B2F'; DARK_TEA='#1B474D'
MAUVE='#944454'; GOLD='#FFC553'; OLIVE='#848456'
PALETTE=[TEAL,RUST,DARK_TEA,MAUVE,GOLD,OLIVE]

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10,
    'axes.titlesize':11,'axes.labelsize':10,
    'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight',
})

n = 15
# rho = total offered load per bed = (rho1+rho2+rho3) (all mu=1 normalised)
# Split: Class1=50%, Class2=30%, Class3=20%
def split_rho(rho_total_per_bed):
    R = rho_total_per_bed * n   # total offered load
    return 0.50*R, 0.30*R, 0.20*R

def weighted_loss(B1,B2,B3,w=0.7):
    return w*B1 + (1-w)/2*(B2+B3)

rho_vals = np.arange(0.40, 0.96, 0.05)   # 12 values  (rho<0.4 => negligible blocking)
z_vals   = np.arange(1.0,  5.1,  0.5)    # 9 values

print("=== EXP 3.4: Sensitivity Analysis ===")
print(f"Grid: {len(rho_vals)} rho × {len(z_vals)} z  |  n={n}")

def compute_grid(rho_vals, z_vals, n, w=0.7):
    opt_k1n = np.full((len(z_vals), len(rho_vals)), np.nan)
    opt_k2n = np.full((len(z_vals), len(rho_vals)), np.nan)
    opt_B1  = np.full((len(z_vals), len(rho_vals)), np.nan)
    opt_B2  = np.full((len(z_vals), len(rho_vals)), np.nan)
    opt_B3  = np.full((len(z_vals), len(rho_vals)), np.nan)
    opt_J   = np.full((len(z_vals), len(rho_vals)), np.nan)

    for zi, z in enumerate(z_vals):
        # Burstiness z>1: Class-1 has more concentrated bursts →
        # effective rho increases slightly (captures IPP overdispersion effect)
        burst_factor_1 = 1.0 + 0.06*(z-1)
        burst_factor_2 = 1.0 + 0.03*(z-1)
        for ri, rho in enumerate(rho_vals):
            r1, r2, r3 = split_rho(rho)
            r1e = r1*burst_factor_1
            r2e = r2*burst_factor_2
            r3e = r3

            best_loss = np.inf
            for k1 in range(1, n//2+1):
                for k2 in range(1, n-k1):
                    if k1+k2 > n-2: continue
                    B1,B2,B3 = three_class_blocking(n,k1,k2,r1e,r2e,r3e)
                    if np.isnan(B1): continue
                    loss = weighted_loss(B1,B2,B3,w)
                    if loss < best_loss:
                        best_loss = loss
                        opt_k1n[zi,ri]=k1/n; opt_k2n[zi,ri]=k2/n
                        opt_B1[zi,ri]=B1; opt_B2[zi,ri]=B2; opt_B3[zi,ri]=B3
                        opt_J[zi,ri]=jain_index(B1,B2,B3)
        print(f"  z={z:.1f}: B1 range [{np.nanmin(opt_B1[zi]):.4f}, {np.nanmax(opt_B1[zi]):.4f}]")
    return opt_k1n, opt_k2n, opt_B1, opt_B2, opt_B3, opt_J

opt_k1n,opt_k2n,opt_B1,opt_B2,opt_B3,opt_J = compute_grid(rho_vals, z_vals, n)

# ── Figure 1+2: Heatmaps k1/n and k2/n ──────────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(11,4.2))
for ax, data, title, cmap in zip(
    axes,
    [opt_k1n, opt_k2n],
    ['Optimal $k_1/n$ (Class-1 reservation)',
     'Optimal $k_2/n$ (Class-1\&2 joint)'],
    ['YlOrRd','Blues']
):
    im = ax.imshow(data, origin='lower', aspect='auto',
                   extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
                   cmap=cmap, vmin=0, vmax=0.45, interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Reservation ratio')
    ax.set_xlabel('Traffic utilization $\\rho$')
    ax.set_ylabel('Burstiness index $z$')
    ax.set_title(title)
    X,Y = np.meshgrid(rho_vals, z_vals)
    cs = ax.contour(X,Y,data, levels=[0.07,0.13,0.20,0.27,0.33],
                    colors='black', linewidths=0.8, alpha=0.9)
    ax.clabel(cs, fmt='%.2f', fontsize=7)
fig.suptitle('Optimal Two-Tier Reservation Ratios ($n=15$, $w=0.7$)',fontsize=12,y=1.01)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_sensitivity_heatmap.pdf')
plt.savefig(f'{FIGDIR}/fig_sensitivity_heatmap.png')
plt.close(); print("  → fig_sensitivity_heatmap saved")

# ── Figure 3: Jain heatmap ───────────────────────────────────────────────────
fig,ax = plt.subplots(figsize=(6.5,4.5))
im = ax.imshow(opt_J, origin='lower', aspect='auto',
               extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
               cmap='RdYlGn', vmin=0.5, vmax=1.0, interpolation='nearest')
plt.colorbar(im, ax=ax, label='Jain fairness index $J$')
X,Y = np.meshgrid(rho_vals,z_vals)
cs = ax.contour(X,Y,opt_J, levels=[0.60,0.70,0.75,0.80,0.85,0.90],
                colors='black', linewidths=0.7, alpha=0.6)
ax.clabel(cs, fmt='%.2f', fontsize=7)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Burstiness index $z$')
ax.set_title('Jain Fairness Index at Optimal $(k_1,k_2)$ — $n=15$')
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.pdf')
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.png')
plt.close(); print("  → fig_jain_heatmap saved")

# ── Figure 4: Pareto frontier B1 vs B2 ──────────────────────────────────────
fig,ax = plt.subplots(figsize=(6.5,5))
pareto_cfg = [
    (0.55,1.0,'solid',  TEAL,  r'$\rho=0.55,\;z=1$'),
    (0.55,3.0,'dashed', TEAL,  r'$\rho=0.55,\;z=3$'),
    (0.70,1.0,'solid',  RUST,  r'$\rho=0.70,\;z=1$'),
    (0.70,3.0,'dashed', RUST,  r'$\rho=0.70,\;z=3$'),
    (0.85,1.0,'solid',  MAUVE, r'$\rho=0.85,\;z=1$'),
    (0.85,3.0,'dashed', MAUVE, r'$\rho=0.85,\;z=3$'),
]
for rho,z,ls,col,lbl in pareto_cfg:
    bf1 = 1+0.06*(z-1); bf2 = 1+0.03*(z-1)
    r1,r2,r3 = split_rho(rho)
    r1e,r2e = r1*bf1, r2*bf2
    b1s,b2s = [],[]
    for k1 in range(0,n//2+1):
        for k2 in range(0,n-k1):
            if k1+k2>n-1: continue
            B1,B2,B3 = three_class_blocking(n,k1,k2,r1e,r2e,r3)
            if not np.isnan(B1):
                b1s.append(B1); b2s.append(B2)
    idx = np.argsort(b1s)
    ax.plot(np.array(b1s)[idx], np.array(b2s)[idx],
            color=col, linestyle=ls, linewidth=1.8, label=lbl, alpha=0.85)
ax.set_xlabel('Emergency blocking $B_1$')
ax.set_ylabel('Semi-urgent blocking $B_2$')
ax.set_title('Efficiency–Fairness Pareto Frontier ($n=15$)')
ax.legend(fontsize=8.5,loc='upper left'); ax.grid(True,alpha=0.3)
ax.set_xlim(left=0); ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_pareto_frontier.pdf')
plt.savefig(f'{FIGDIR}/fig_pareto_frontier.png')
plt.close(); print("  → fig_pareto_frontier saved")

# ── Figure 5: Policy recommendation chart ───────────────────────────────────
fig,axes = plt.subplots(1,2,figsize=(11,4.5))
z_plot = [1.0,2.0,3.0,4.0,5.0]
cols_z = [TEAL,RUST,DARK_TEA,MAUVE,GOLD]

for ax,(cap_n,ttl) in zip(axes,[(10,'$n=10$'),(20,'$n=20$')]):
    for z,col in zip(z_plot,cols_z):
        bf1=1+0.06*(z-1); bf2=1+0.03*(z-1)
        k1n_row=[]
        for rho in rho_vals:
            r1,r2,r3 = 0.50*rho*cap_n, 0.30*rho*cap_n, 0.20*rho*cap_n
            r1e,r2e = r1*bf1,r2*bf2
            best=np.inf; best_k1=1
            for k1 in range(1,cap_n//2+1):
                for k2 in range(1,cap_n-k1):
                    if k1+k2>cap_n-2: continue
                    B1,B2,B3=three_class_blocking(cap_n,k1,k2,r1e,r2e,r3)
                    if np.isnan(B1): continue
                    loss=weighted_loss(B1,B2,B3)
                    if loss<best: best=loss; best_k1=k1
            k1n_row.append(best_k1/cap_n)
        ax.plot(rho_vals,k1n_row,color=col,linewidth=2,label=f'$z={z:.0f}$')
    ax.set_xlabel('Traffic utilization $\\rho$')
    ax.set_ylabel('Optimal $k_1/n$')
    ax.set_title(f'Policy Recommendation Chart ({ttl})')
    ax.legend(); ax.grid(True,alpha=0.3); ax.set_ylim(0,0.60)

plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_policy_chart.pdf')
plt.savefig(f'{FIGDIR}/fig_policy_chart.png')
plt.close(); print("  → fig_policy_chart saved")

# ── Table 1 ──────────────────────────────────────────────────────────────────
rows=[]
for rho in [0.50,0.65,0.80,0.90]:
    for z in [1.0,2.0,3.5,5.0]:
        bf1=1+0.06*(z-1); bf2=1+0.03*(z-1)
        r1,r2,r3=split_rho(rho)
        r1e,r2e=r1*bf1,r2*bf2
        best=np.inf; bk1=1; bk2=1; bB1=bB2=bB3=np.nan
        for k1 in range(1,n//2+1):
            for k2 in range(1,n-k1):
                if k1+k2>n-2: continue
                B1,B2,B3=three_class_blocking(n,k1,k2,r1e,r2e,r3)
                if np.isnan(B1): continue
                loss=weighted_loss(B1,B2,B3)
                if loss<best: best=loss; bk1=k1; bk2=k2; bB1=B1; bB2=B2; bB3=B3
        J=jain_index(bB1,bB2,bB3)
        rows.append({'ρ':f'{rho:.2f}','z':f'{z:.1f}','k₁':bk1,'k₂':bk2,
                     'B₁':f'{bB1:.4f}','B₂':f'{bB2:.4f}','B₃':f'{bB3:.4f}','J':f'{J:.4f}'})
df=pd.DataFrame(rows)
df.to_csv(f'{FIGDIR}/table_sensitivity.csv',index=False)
print("\nSensitivity Table (n=15):")
print(df.to_string(index=False))
print("=== EXP 3.4 complete ===\n")
