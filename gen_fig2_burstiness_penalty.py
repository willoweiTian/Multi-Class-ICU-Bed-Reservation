"""
Generate Fig 2: Burstiness penalty heatmap.
B_penalty(rho, z) = B1_IPP(k1*, k2*) - B1_Poisson(k1*, k2*)
where (k1*, k2*) is the Poisson-optimal pair for each rho.
This legitimately depends on both rho (through rho1,rho2,rho3) and z
(through the IPP parameters derived via two-moment matching).
"""
import numpy as np, time
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product as iproduct
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import three_class_blocking, jain_index

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,
    'axes.titlesize':17,'axes.labelsize':16,'xtick.labelsize':13,
    'ytick.labelsize':13,'legend.fontsize':12,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight'})

n = 15
rho_vals = np.arange(0.40, 0.96, 0.05)   # 12 values
z_vals   = np.arange(1.0,  5.1,  0.5)    # 9 values
p_on = 0.60   # fixed ON-fraction for IPP derivation

def split_rho(rho):
    R = rho * n; return 0.50*R, 0.30*R, 0.20*R

def weighted_loss(B1,B2,B3,w=0.7):
    return w*B1 + (1-w)/2*(B2+B3)

def ipp_B1(n, k1, k2, rho1, rho2, rho3, z1, z2, z3, p_on, mu=1.0):
    """Compute B1 under IPP arrivals using full CTMC steady-state."""
    lam_bar = [rho1*mu, rho2*mu, rho3*mu]
    zs = [z1, z2, z3]
    lam_list, om_list, gam_list = [], [], []
    for r in range(3):
        lb = lam_bar[r]; z = zs[r]
        if z <= 1.0: z = 1.0001
        om = 2*lb/(z-1)
        lam = lb/p_on
        gam = 2*(lam-lb)/(z-1)
        lam_list.append(lam); om_list.append(om); gam_list.append(gam)

    j_max = n-k1; l_max = n-k1-k2
    states = [(i,j,l,x1,x2,x3)
              for i in range(n+1) for j in range(j_max+1) for l in range(l_max+1)
              for x1,x2,x3 in iproduct([0,1],[0,1],[0,1])
              if i+j+l <= n]
    idx = {s:k for k,s in enumerate(states)}
    N = len(states)
    Q = lil_matrix((N,N))

    lam1,lam2,lam3 = lam_list
    om1,om2,om3 = om_list
    gam1,gam2,gam3 = gam_list

    for k,(i,j,l,x1,x2,x3) in enumerate(states):
        s = i+j+l; diag = 0.0
        # Phase transitions
        for xi,om,gam,pos in [(x1,om1,gam1,0),(x2,om2,gam2,1),(x3,om3,gam3,2)]:
            r = om if xi==0 else gam
            nb = list((i,j,l,x1,x2,x3))
            nb[3+pos] = 1-xi
            nb = tuple(nb)
            if nb in idx: Q[k,idx[nb]] += r; diag -= r
        # Arrivals
        for cls, lam, cap, ni in [(0,lam1,n,(i+1,j,l,x1,x2,x3)),
                                   (1,lam2,j_max,(i,j+1,l,x1,x2,x3)),
                                   (2,lam3,l_max,(i,j,l+1,x1,x2,x3))]:
            xi_on = [x1,x2,x3][cls]
            cnt = [j,l][cls-1] if cls>0 else s
            cap_ok = (s<n) if cls==0 else ([j,l][cls-1]<[j_max,l_max][cls-1] and s<n)
            if xi_on==1 and cap_ok:
                if ni in idx: Q[k,idx[ni]] += lam; diag -= lam
        # Service
        for cnt,mu_r,nb in [(i,mu,(i-1,j,l,x1,x2,x3)),
                             (j,mu,(i,j-1,l,x1,x2,x3)),
                             (l,mu,(i,j,l-1,x1,x2,x3))]:
            if cnt>0 and nb in idx: Q[k,idx[nb]] += cnt*mu_r; diag -= cnt*mu_r
        Q[k,k] += diag

    A = Q.tocsr().T.tolil(); A[-1,:] = 1.0
    b = np.zeros(N); b[-1] = 1.0
    pi = spsolve(A.tocsr(), b)

    blk1 = tot1 = 0.0
    for k,(i,j,l,x1,x2,x3) in enumerate(states):
        s=i+j+l
        if x1==1:
            tot1 += pi[k]*lam1
            if s>=n: blk1 += pi[k]*lam1
    return blk1/max(tot1,1e-15)

# Step 1: find optimal (k1,k2) from Poisson for each rho
print("Step 1: Poisson optimal policy...")
opt_k1 = {}; opt_k2 = {}; B1_poisson = {}
for rho in rho_vals:
    r1,r2,r3 = split_rho(rho)
    best=np.inf; bk1=1; bk2=1; bB1=np.nan
    for k1 in range(1,n//2+1):
        for k2 in range(1,n-k1):
            if k1+k2>n-2: continue
            B1,B2,B3=three_class_blocking(n,k1,k2,r1,r2,r3)
            if np.isnan(B1): continue
            if weighted_loss(B1,B2,B3)<best:
                best=weighted_loss(B1,B2,B3); bk1=k1; bk2=k2; bB1=B1
    opt_k1[rho]=bk1; opt_k2[rho]=bk2; B1_poisson[rho]=bB1
print(f"  Done. k1* range: {min(opt_k1.values())} to {max(opt_k1.values())}")

# Step 2: compute IPP B1 at each (rho,z) using optimal Poisson (k1,k2)
print("Step 2: IPP blocking at Poisson-optimal policy...")
penalty = np.full((len(z_vals), len(rho_vals)), np.nan)
B1_ipp_grid = np.full((len(z_vals), len(rho_vals)), np.nan)

t_start = time.time()
for zi, z in enumerate(z_vals):
    for ri, rho in enumerate(rho_vals):
        r1,r2,r3 = split_rho(rho)
        k1 = opt_k1[rho]; k2 = opt_k2[rho]
        B1_p = B1_poisson[rho]
        # IPP with z for all three classes (same z for simplicity)
        # In practice z1>z2>z3, but here we use a single z as the sweep parameter
        B1_i = ipp_B1(n, k1, k2, r1, r2, r3, z, max(z*0.8,1.001), max(z*0.6,1.001), p_on)
        penalty[zi,ri] = B1_i - B1_p
        B1_ipp_grid[zi,ri] = B1_i
        elapsed = time.time()-t_start
        done = zi*len(rho_vals)+ri+1
        total = len(z_vals)*len(rho_vals)
        eta = elapsed/done*(total-done)
        print(f"  ({zi+1}/{len(z_vals)},{ri+1}/{len(rho_vals)}) rho={rho:.2f} z={z:.1f} "
              f"B1_Poisson={B1_p:.4f} B1_IPP={B1_i:.4f} "
              f"penalty={B1_i-B1_p:.4f}  ETA:{eta:.0f}s")

print(f"\nTotal time: {time.time()-t_start:.1f}s")
print(f"Penalty range: [{np.nanmin(penalty):.4f}, {np.nanmax(penalty):.4f}]")

# Figure
fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
TEAL='#20808D'; RUST='#A84B2F'

# Left: burstiness penalty
ax = axes[0]
im = ax.imshow(penalty, origin='lower', aspect='auto',
               extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
               cmap='YlOrRd', vmin=0, interpolation='nearest')
cbar = plt.colorbar(im, ax=ax, label='Burstiness penalty $\\Delta B_1 = B_1^{\\rm IPP} - B_1^{\\rm Pois}$')
cbar.ax.tick_params(labelsize=13)
cbar.set_label('Burstiness penalty $\\Delta B_1 = B_1^{\\rm IPP} - B_1^{\\rm Pois}$', fontsize=16)
X,Y = np.meshgrid(rho_vals, z_vals)
cs = ax.contour(X,Y,penalty, levels=5, colors='black', linewidths=1.4, alpha=0.85)
ax.clabel(cs, fmt='%.3f', fontsize=12, inline=True)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Index of dispersion $z$')
ax.set_title('Burstiness Penalty $\\Delta B_1$ (IPP vs Poisson)')

# Right: B1 under IPP
ax = axes[1]
im2 = ax.imshow(B1_ipp_grid, origin='lower', aspect='auto',
                extent=[rho_vals[0],rho_vals[-1],z_vals[0],z_vals[-1]],
                cmap='Blues', interpolation='nearest')
cbar2 = plt.colorbar(im2, ax=ax, label='Emergency blocking $B_1^{\\rm IPP}$')
cbar2.ax.tick_params(labelsize=13)
cbar2.set_label('Emergency blocking $B_1^{\\rm IPP}$', fontsize=16)
cs2 = ax.contour(X,Y,B1_ipp_grid, levels=5, colors='black', linewidths=1.4, alpha=0.85)
ax.clabel(cs2, fmt='%.3f', fontsize=12, inline=True)
ax.set_xlabel('Traffic utilization $\\rho$')
ax.set_ylabel('Index of dispersion $z$')
ax.set_title('Emergency Blocking $B_1^{\\rm IPP}$ at Poisson-Optimal $(k_1,k_2)$')

fig.suptitle('IPP vs Poisson: Effect of Burstiness on Emergency Blocking ($n=15$)', fontsize=18, y=1.03)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.pdf')
plt.savefig(f'{FIGDIR}/fig_jain_heatmap.png')
plt.close()
print("Saved fig_jain_heatmap (burstiness penalty + IPP B1)")
