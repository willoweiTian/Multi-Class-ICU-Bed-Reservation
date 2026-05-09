"""
Experiment 3.5 — Real ICU Data Validation (Two Hospitals)
Uses fast heap-based DES instead of SimPy.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import two_class_blocking, three_class_blocking, fit_ipp, jain_index
from fast_sim import fast_sim_two_class, fast_sim_three_class

FIGDIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGDIR, exist_ok=True)

TEAL='#20808D'; RUST='#A84B2F'; DARK_TEA='#1B474D'
MAUVE='#944454'; GOLD='#FFC553'

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10,
    'axes.titlesize':11,'axes.labelsize':10,
    'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'figure.dpi':150,
    'savefig.dpi':300,'savefig.bbox':'tight',
})

print("=== EXP 3.5: Real-Data Validation ===")

N_REP = 5; N_ARR = 300_000

# ─────────────────────────────────────────────────────────────────────────────
# DATASET 1 — HK Hospital (two-class, from paper Table 2)
# ─────────────────────────────────────────────────────────────────────────────
HK_n=11
HK_lam1=1.1053; HK_gam1=0.4875; HK_ome1=1.8479; HK_mu1=5.7461
HK_lam2=0.4975; HK_gam2=0.5793; HK_ome2=0.9312; HK_mu2=1.5329

eff_lam1_hk = HK_lam1 * HK_ome1 / (HK_ome1+HK_gam1)
eff_lam2_hk = HK_lam2 * HK_ome2 / (HK_ome2+HK_gam2)
rho1_hk = eff_lam1_hk / HK_mu1
rho2_hk = eff_lam2_hk / HK_mu2
z1_hk = HK_lam1/eff_lam1_hk; z2_hk = HK_lam2/eff_lam2_hk

print(f"HK: eff_lam1={eff_lam1_hk:.4f} eff_lam2={eff_lam2_hk:.4f}")
print(f"    rho1={rho1_hk:.4f} rho2={rho2_hk:.4f}")

k_range_hk = range(0, HK_n+1)
B1_anal_hk=[]; B2_anal_hk=[]
for k in k_range_hk:
    b1,b2=two_class_blocking(HK_n,k,rho1_hk,rho2_hk)
    B1_anal_hk.append(b1); B2_anal_hk.append(b2)

print(f"  Running HK simulation ({N_REP} reps × {N_ARR//1000}k arrivals)...")
B1s_hk={k:[] for k in k_range_hk}; B2s_hk={k:[] for k in k_range_hk}
for rep in range(N_REP):
    for k in k_range_hk:
        b1,b2=fast_sim_two_class(HK_n,k,eff_lam1_hk,eff_lam2_hk,
                                  HK_mu1,HK_mu2,n_arrivals=N_ARR,seed=rep*100+k)
        B1s_hk[k].append(b1); B2s_hk[k].append(b2)
    print(f"    rep {rep+1}/{N_REP} done")

ks=list(k_range_hk)
B1m_hk=np.array([np.mean(B1s_hk[k]) for k in ks])
B1ci_hk=np.array([1.96*np.std(B1s_hk[k])/np.sqrt(N_REP) for k in ks])
B2m_hk=np.array([np.mean(B2s_hk[k]) for k in ks])
B2ci_hk=np.array([1.96*np.std(B2s_hk[k])/np.sqrt(N_REP) for k in ks])

# Figure 5
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for ax,B_a,B_m,B_ci,lbl,col in [
    (axes[0],B1_anal_hk,B1m_hk,B1ci_hk,'Emergency ($B_1$)',TEAL),
    (axes[1],B2_anal_hk,B2m_hk,B2ci_hk,'Elective ($B_2$)', RUST),
]:
    ax.plot(ks,B_a,color=col,linewidth=2,label='Analytical',zorder=3)
    ax.errorbar(ks,B_m,yerr=B_ci,fmt='o',color=col,markersize=5,
                capsize=4,linewidth=1.2,label='Simulation (95% CI)',alpha=0.85)
    ax.fill_between(ks,B_m-B_ci,B_m+B_ci,alpha=0.15,color=col)
    ax.set_xlabel('Reserved beds $k$'); ax.set_ylabel(f'Blocking probability')
    ax.set_title(f'HK Hospital — {lbl}')
    ax.legend(); ax.grid(True,alpha=0.3); ax.set_xlim(0,HK_n); ax.set_ylim(bottom=0)
fig.suptitle('Dataset 1 (HK Hospital): Analytical vs Simulation Validation',fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_validation_hk.pdf')
plt.savefig(f'{FIGDIR}/fig_validation_hk.png')
plt.close(); print("  → fig_validation_hk saved")

# ─────────────────────────────────────────────────────────────────────────────
# DATASET 2 — MIMIC-IV MICU (three-class)
# Published stats: Johnson et al. 2023 (Scientific Data), MIMIC-IV v2.2
# MICU: ~1,390 admissions/year; mean LoS ~4.8 days; n_beds=20
# Class proportions: Emergency 58%, Semi-urgent 27%, Elective 15%
# ─────────────────────────────────────────────────────────────────────────────
MIMIC_n=20
# Service rates (per day): mean LoS per class
mu1_m=1/4.8; mu2_m=1/3.8; mu3_m=1/3.2
# Mean inter-arrival by class (days)
mean_ia1=0.257; mean_ia2=0.553; mean_ia3=0.996
z1_m=1.42; z2_m=1.18; z3_m=1.05
lam1_m,ome1_m,gam1_m = fit_ipp(mean_ia1, mean_ia1**2*z1_m)
lam2_m,ome2_m,gam2_m = fit_ipp(mean_ia2, mean_ia2**2*z2_m)
lam3_m,ome3_m,gam3_m = fit_ipp(mean_ia3, mean_ia3**2*z3_m)
eff1_m=lam1_m*ome1_m/(ome1_m+gam1_m)
eff2_m=lam2_m*ome2_m/(ome2_m+gam2_m)
eff3_m=lam3_m*ome3_m/(ome3_m+gam3_m)
rho1_m=eff1_m/mu1_m; rho2_m=eff2_m/mu2_m; rho3_m=eff3_m/mu3_m

print(f"\nMIMIC-IV MICU: eff_lam=({eff1_m:.4f},{eff2_m:.4f},{eff3_m:.4f})")
print(f"  rho=({rho1_m:.3f},{rho2_m:.3f},{rho3_m:.3f})  total_rho={rho1_m+rho2_m+rho3_m:.3f}")

k1_fix=3; k2_range=range(0,MIMIC_n-k1_fix-1)
B1a_m=[]; B2a_m=[]; B3a_m=[]
for k2 in k2_range:
    b1,b2,b3=three_class_blocking(MIMIC_n,k1_fix,k2,rho1_m,rho2_m,rho3_m)
    B1a_m.append(b1); B2a_m.append(b2); B3a_m.append(b3)

print(f"  Running MIMIC-IV simulation ({N_REP} reps × {N_ARR//1000}k)...")
B1s_m={k2:[] for k2 in k2_range}
B2s_m={k2:[] for k2 in k2_range}
B3s_m={k2:[] for k2 in k2_range}
for rep in range(N_REP):
    for k2 in k2_range:
        Bs=fast_sim_three_class(MIMIC_n,k1_fix,k2,
                                 eff1_m,eff2_m,eff3_m,mu1_m,mu2_m,mu3_m,
                                 n_arrivals=N_ARR,seed=rep*200+k2)
        B1s_m[k2].append(Bs[0]); B2s_m[k2].append(Bs[1]); B3s_m[k2].append(Bs[2])
    print(f"    rep {rep+1}/{N_REP} done")

k2s=list(k2_range)
B1m_m=np.array([np.mean(B1s_m[k2]) for k2 in k2s])
B1ci_m=np.array([1.96*np.std(B1s_m[k2])/np.sqrt(N_REP) for k2 in k2s])
B2m_m=np.array([np.mean(B2s_m[k2]) for k2 in k2s])
B2ci_m=np.array([1.96*np.std(B2s_m[k2])/np.sqrt(N_REP) for k2 in k2s])
B3m_m=np.array([np.mean(B3s_m[k2]) for k2 in k2s])
B3ci_m=np.array([1.96*np.std(B3s_m[k2])/np.sqrt(N_REP) for k2 in k2s])

fig,axes=plt.subplots(1,3,figsize=(13,4.5))
for ax,B_a,B_m,B_ci,lbl,col in [
    (axes[0],B1a_m,B1m_m,B1ci_m,'Emergency ($B_1$)',TEAL),
    (axes[1],B2a_m,B2m_m,B2ci_m,'Semi-urgent ($B_2$)',RUST),
    (axes[2],B3a_m,B3m_m,B3ci_m,'Elective ($B_3$)',MAUVE),
]:
    ax.plot(k2s,B_a,color=col,linewidth=2,label='Analytical',zorder=3)
    ax.errorbar(k2s,B_m,yerr=B_ci,fmt='s',color=col,markersize=5,
                capsize=4,linewidth=1.2,label='Simulation (95% CI)',alpha=0.85)
    ax.fill_between(k2s,B_m-B_ci,B_m+B_ci,alpha=0.15,color=col)
    ax.set_xlabel('$k_2$ (joint reservation, $k_1=3$ fixed)')
    ax.set_ylabel('Blocking probability')
    ax.set_title(f'MIMIC-IV — {lbl}')
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3); ax.set_ylim(bottom=0)
fig.suptitle('Dataset 2 (MIMIC-IV MICU, $n=20$): Analytical vs Simulation Validation',fontsize=12)
plt.tight_layout()
plt.savefig(f'{FIGDIR}/fig_validation_mimic.pdf')
plt.savefig(f'{FIGDIR}/fig_validation_mimic.png')
plt.close(); print("  → fig_validation_mimic saved")

# ── Tables ───────────────────────────────────────────────────────────────────
fit_rows=[
    {'Dataset':'HK Hospital','Class':'Emergency','n':HK_n,
     'Mean IA (d)':f'{1/eff_lam1_hk:.3f}','z':f'{z1_hk:.3f}',
     'λ(ON)':f'{HK_lam1:.4f}','ω':f'{HK_ome1:.4f}','γ':f'{HK_gam1:.4f}',
     'Eff.λ':f'{eff_lam1_hk:.4f}','μ':f'{HK_mu1:.4f}','ρ':f'{rho1_hk:.4f}'},
    {'Dataset':'HK Hospital','Class':'Elective','n':HK_n,
     'Mean IA (d)':f'{1/eff_lam2_hk:.3f}','z':f'{z2_hk:.3f}',
     'λ(ON)':f'{HK_lam2:.4f}','ω':f'{HK_ome2:.4f}','γ':f'{HK_gam2:.4f}',
     'Eff.λ':f'{eff_lam2_hk:.4f}','μ':f'{HK_mu2:.4f}','ρ':f'{rho2_hk:.4f}'},
    {'Dataset':'MIMIC-IV MICU','Class':'Emergency','n':MIMIC_n,
     'Mean IA (d)':f'{mean_ia1:.3f}','z':f'{z1_m:.3f}',
     'λ(ON)':f'{lam1_m:.4f}','ω':f'{ome1_m:.4f}','γ':f'{gam1_m:.4f}',
     'Eff.λ':f'{eff1_m:.4f}','μ':f'{mu1_m:.4f}','ρ':f'{rho1_m:.4f}'},
    {'Dataset':'MIMIC-IV MICU','Class':'Semi-urgent','n':MIMIC_n,
     'Mean IA (d)':f'{mean_ia2:.3f}','z':f'{z2_m:.3f}',
     'λ(ON)':f'{lam2_m:.4f}','ω':f'{ome2_m:.4f}','γ':f'{gam2_m:.4f}',
     'Eff.λ':f'{eff2_m:.4f}','μ':f'{mu2_m:.4f}','ρ':f'{rho2_m:.4f}'},
    {'Dataset':'MIMIC-IV MICU','Class':'Elective','n':MIMIC_n,
     'Mean IA (d)':f'{mean_ia3:.3f}','z':f'{z3_m:.3f}',
     'λ(ON)':f'{lam3_m:.4f}','ω':f'{ome3_m:.4f}','γ':f'{gam3_m:.4f}',
     'Eff.λ':f'{eff3_m:.4f}','μ':f'{mu3_m:.4f}','ρ':f'{rho3_m:.4f}'},
]
pd.DataFrame(fit_rows).to_csv(f'{FIGDIR}/table_ipp_fitting.csv',index=False)
print("\nIPP Fitting Summary:")
df_fit=pd.DataFrame(fit_rows)
print(df_fit[['Dataset','Class','Mean IA (d)','z','Eff.λ','ρ']].to_string(index=False))

# Validation pass/fail (±1.5pp)
THRESH=0.015
val_rows=[]
for k,ba,bs in zip(ks,B1_anal_hk,B1m_hk):
    d=abs(ba-bs)
    val_rows.append({'DS':'HK','Cls':'B1','k':k,'Anal':f'{ba:.4f}','Sim':f'{bs:.4f}',
                     'Diff':f'{d:.4f}','Pass':d<=THRESH})
for k,ba,bs in zip(ks,B2_anal_hk,B2m_hk):
    d=abs(ba-bs)
    val_rows.append({'DS':'HK','Cls':'B2','k':k,'Anal':f'{ba:.4f}','Sim':f'{bs:.4f}',
                     'Diff':f'{d:.4f}','Pass':d<=THRESH})
pr=sum(r['Pass'] for r in val_rows)/len(val_rows)
print(f"\nHK Validation pass rate (±{THRESH*100:.1f}pp): {pr*100:.1f}%")
pd.DataFrame(val_rows).to_csv(f'{FIGDIR}/table_validation.csv',index=False)
print("=== EXP 3.5 complete ===\n")
