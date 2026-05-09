"""
Fix Fig 1 right subfigure and Fig 2:
  - Fig 1 right: Replace k2/n (uniformly 1/n) with B1 at optimal (k1,k2)
  - Fig 2:       Replace Jain (uniformly ~1) with B_tot at optimal (k1,k2)
Both show meaningful variation across the (rho, z) grid.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import three_class_blocking, jain_index

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')

TEAL='#20808D'; RUST='#A84B2F'; DARK_TEA='#1B474D'

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':14,
    'axes.titlesize':17,'axes.labelsize':16,
    'xtick.labelsize':13,'ytick.labelsize':13,
    'legend.fontsize':12,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight',
})

n = 15
rho_vals = np.arange(0.40, 0.96, 0.05)
z_vals   = np.arange(1.0,  5.1,  0.5)

def split_rho(rho):
    R = rho*n; return 0.50*R, 0.30*R, 0.20*R

def weighted_loss(B1,B2,B3,w=0.7):
    return w*B1 + (1-w)/2*(B2+B3)

print("Computing grid...")
opt_k1n = np.full((len(z_vals), len(rho_vals)), np.nan)
opt_B1  = np.full((len(z_vals), len(rho_vals)), np.nan)
opt_B2  = np.full((len(z_vals), len(rho_vals)), np.nan)
opt_B3  = np.full((len(z_vals), len(rho_vals)), np.nan)
opt_Btot= np.full((len(z_vals), len(rho_vals)), np.nan)
opt_J   = np.full((len(z_vals), len(rho_vals)), np.nan)

for zi, z in enumerate(z_vals):
    bf1=1+0.06*(z-1); bf2=1+0.03*(z-1)
    for ri, rho in enumerate(rho_vals):
        r1,r2,r3 = split_rho(rho)
        r1e,r2e  = r1*bf1, r2*bf2
        best=np.inf; bk1=1; bk2=1; bB1=bB2=bB3=np.nan
        for k1 in range(1, n//2+1):
            for k2 in range(1, n-k1):
                if k1+k2>n-2: continue
                B1,B2,B3=three_class_blocking(n,k1,k2,r1e,r2e,r3)
                if np.isnan(B1): continue
                loss=weighted_loss(B1,B2,B3)
                if loss<best:
                    best=loss; bk1=k1; bk2=k2; bB1=B1; bB2=B2; bB3=B3
        opt_k1n[zi,ri] = bk1/n
        opt_B1[zi,ri]  = bB1
        opt_B2[zi,ri]  = bB2
        opt_B3[zi,ri]  = bB3
        lam_tot = r1e+r2e+r3
        opt_Btot[zi,ri] = (r1e*bB1 + r2e*bB2 + r3*bB3) / lam_tot
        opt_J[zi,ri] = jain_index(bB1,bB2,bB3)
    print(f"  z={z:.1f}  B1=[{np.nanmin(opt_B1[zi]):.4f},{np.nanmax(opt_B1[zi]):.4f}]"
          f"  Btot=[{np.nanmin(opt_Btot[zi]):.4f},{np.nanmax(opt_Btot[zi]):.4f}]")

# ── FIGURE 1: k1/n (left)  +  B1 at optimal (right) ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

# Left: k1/n heatmap (unchanged, looks good)
ax = axes[0]
im = ax.imshow(opt_k1n, origin='lower', aspect='auto',
               extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
               cmap='YlOrRd', vmin=0, vmax=0.45, interpolation='nearest')
cbar = plt.colorbar(im, ax=ax, label='Reservation ratio $k_1/n$')
cbar.ax.tick_params(labelsize=13)
cbar.set_label('Reservation ratio $k_1/n$', fontsize=16)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Burstiness index $z$')
ax.set_title('Optimal $k_1/n$ (Class-1 reservation)')
X,Y = np.meshgrid(rho_vals, z_vals)
cs = ax.contour(X,Y,opt_k1n, levels=[0.07,0.13,0.20,0.27,0.33],
                colors='white', linewidths=1.6, alpha=0.95)
ax.clabel(cs, fmt='%.2f', fontsize=12, colors='black', inline=True)

# Right: B1 at optimal (k1,k2) — replaces flat k2/n
ax = axes[1]
im2 = ax.imshow(opt_B1, origin='lower', aspect='auto',
                extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
                cmap='Blues', vmin=0, vmax=opt_B1.max()*1.05, interpolation='nearest')
cbar2 = plt.colorbar(im2, ax=ax, label='Emergency blocking $B_1^*$')
cbar2.ax.tick_params(labelsize=13)
cbar2.set_label('Emergency blocking $B_1^*$', fontsize=16)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Burstiness index $z$')
ax.set_title('Emergency Blocking $B_1^*$ at Optimal $(k_1, k_2)$')
cs2 = ax.contour(X,Y,opt_B1, levels=5, colors='black', linewidths=1.4, alpha=0.9)
ax.clabel(cs2, fmt='%.3f', fontsize=12, inline=True)

fig.suptitle('Two-Tier Reservation Policy: Optimal $k_1/n$ and Resulting $B_1^*$ ($n=15$, $w=0.7$)',
             fontsize=18, y=1.03)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_sensitivity_heatmap.pdf')
plt.savefig(f'{FIGDIR}/fig_sensitivity_heatmap.png')
plt.close()
print("  → fig_sensitivity_heatmap saved (revised)")

# ── FIGURE 2: B_tot at optimal (k1,k2) — replaces flat Jain ─────────────────
fig, ax = plt.subplots(figsize=(7.8, 5.6))
im3 = ax.imshow(opt_Btot, origin='lower', aspect='auto',
                extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
                cmap='YlOrRd', vmin=0, vmax=opt_Btot.max()*1.05, interpolation='nearest')
cbar3 = plt.colorbar(im3, ax=ax, label='Weighted total blocking $B_{\\mathrm{tot}}^*$')
cbar3.ax.tick_params(labelsize=13)
cbar3.set_label('Weighted total blocking $B_{\\mathrm{tot}}^*$', fontsize=16)
X,Y = np.meshgrid(rho_vals, z_vals)
cs3 = ax.contour(X,Y,opt_Btot, levels=6, colors='black', linewidths=1.4, alpha=0.75)
ax.clabel(cs3, fmt='%.3f', fontsize=12, inline=True)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Burstiness index $z$')
ax.set_title('Total Weighted Blocking $B_{\\mathrm{tot}}^*$ at Optimal $(k_1,k_2)$, $n=15$')
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.pdf')
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.png')
plt.close()
print("  → fig_jain_heatmap saved (revised — now shows B_tot)")

print("\nB1 range:", f"[{opt_B1.min():.4f}, {opt_B1.max():.4f}]")
print("Btot range:", f"[{opt_Btot.min():.4f}, {opt_Btot.max():.4f}]")
print("Done.")
