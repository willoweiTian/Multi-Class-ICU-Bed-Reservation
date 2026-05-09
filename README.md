# Multi-Class ICU Bed Reservation under Bursty Arrivals

> **Code repository for the paper:**
> Wei Tian, Anqi Wang, Hanzhi Zhang, and Jingjin Wu.
> *"Multi-Class ICU Bed Reservation under Bursty Arrivals: A Generalized Loss-Model Framework with Fairness Optimization."*
> *Mathematics*, 2026. (under revision)

---

## Overview

This repository provides the full Python implementation for a three-class ICU bed reservation model under a two-tier coordinate threshold policy $(k_1, k_2)$. The framework covers:

- **Exact product-form blocking probabilities** under Poisson arrivals ($B_1, B_2, B_3$ in closed form)
- **IPP (Interrupted Poisson Process) arrival model** — three independent IPPs superimposed into an 8-phase MMPP, solved via a block-tridiagonal Markov chain
- **Heap-based discrete-event simulation (DES)** for model validation
- **Parameter sensitivity sweep** across traffic utilization $\rho$ and burstiness index $z$
- **Fairness-constrained optimization** of $(k_1^*, k_2^*)$ using Jain fairness index
- **LoS insensitivity study** across 6 service-time distributions

All figures and tables in the paper are fully reproducible from this code.

---

## Repository Structure

```
.
├── core.py                      # Core analytical and simulation library
├── fast_sim.py                  # Fast heap-based DES (NumPy, no SimPy)
├── exp34_sensitivity.py         # Experiment: parameter sensitivity sweep (Figs 1–2, Table 6, policy charts)
├── exp35_validation.py          # Experiment: MIMIC-IV validation (Figs 4–5)
├── exp36_los_3class.py          # Experiment: LoS insensitivity study (Fig 6)
├── fix_figures.py               # Regenerate Fig 1 (heatmap) and Fig 4 (policy chart)
├── fix_pareto_b3.py             # Regenerate Fig 3 (Pareto frontier B1 vs B2 and B1 vs B3)
└── gen_fig2_burstiness_penalty.py  # Regenerate Fig 2 (IPP burstiness penalty heatmap)
```

### Module descriptions

| File | Description |
|---|---|
| `core.py` | Analytical blocking formulas (2-class and 3-class product-form); IPP two-moment matching; SimPy-based DES; Jain fairness index |
| `fast_sim.py` | High-speed heap-based DES for 2-class and 3-class models; supports 6 LoS distributions (Exponential, Erlang-2, Erlang-5, Weibull κ=0.5, Weibull κ=2, Log-normal) |
| `exp34_sensitivity.py` | Sweeps $\rho \in [0.40, 0.95]$ and $z \in [1.0, 5.0]$; computes optimal $(k_1^*, k_2^*)$ by weighted-loss surrogate; generates heatmaps, Pareto frontiers, and policy charts |
| `exp35_validation.py` | Validates analytical model against MIMIC-IV MICU dataset using DES; 5 replications × $3\times10^5$ arrivals per run |
| `exp36_los_3class.py` | Tests blocking probability insensitivity to LoS distribution across 6 distributions and 4 $(\rho,z)$ settings; 4 replications × $3\times10^5$ arrivals |
| `fix_figures.py` | Standalone script to regenerate the sensitivity heatmap and policy chart figures |
| `fix_pareto_b3.py` | Standalone script to regenerate the efficiency-fairness Pareto frontier |
| `gen_fig2_burstiness_penalty.py` | Standalone script to regenerate the IPP burstiness penalty heatmap |

---

## Model Description

### Patient Classes and Reservation Policy

The ICU has $n$ beds shared among three patient classes:

| Class | Type | Priority |
|---|---|---|
| Class 1 | Emergency / unplanned critical | Highest |
| Class 2 | Semi-urgent / urgent non-critical | Medium |
| Class 3 | Routine elective / planned | Lowest |

The **two-tier coordinate reservation policy** defines:
- $k_1$ beds reserved exclusively for Class 1
- $k_2$ additional beds reserved jointly for Classes 1 and 2
- $n - k_1 - k_2$ beds shared by all three classes

Admission is governed by per-class occupancy counters $(i, j, l)$, not total occupancy, which is the key structural property enabling product-form solutions.

### Analytical Results

Under **Poisson arrivals**, the steady-state distribution is:

$$\pi(i,j,l) = C \cdot \frac{\rho_1^i}{i!} \cdot \frac{\rho_2^j}{j!} \cdot \frac{\rho_3^l}{l!}, \quad (i,j,l) \in \Omega$$

Blocking probabilities $B_1, B_2, B_3$ are computed in $O(n^3)$ operations.

Under **IPP arrivals**, three independent IPPs are superimposed into an 8-phase MMPP. Blocking probabilities are derived via the lifted rate matrix:

$$P_{\text{block},r} = \frac{\hat{\pi}_{\mathcal{S}_r} \mathbf{L}_r \mathbf{e}}{\hat{\pi} \mathbf{L}_r \mathbf{e}}, \quad \mathbf{L}_r = I_{|\Omega|} \otimes \tilde{\Lambda}_r$$

### Simulation Design

The DES uses a **heap-based event scheduler** (min-heap on departure times):

- Inter-arrival times are drawn from exponential distributions (Poisson case) or from the fitted IPP phase process
- Departure times are pre-computed as arrival time + sampled LoS
- Events are processed in non-decreasing time order; **departures are processed before same-timestamp arrivals** (departure-before-arrival tie-breaking)
- Admission is checked against per-class occupancy counters $(i, j, l)$ and thresholds $(k_1, k_2)$; a blocked patient is immediately discarded (loss model)
- Independent replications use NumPy `default_rng` with seeds $0, 1, \ldots, R-1$ (one seed per replication)

---

## Simulation Parameters

| Parameter | Value | Notes |
|---|---|---|
| Arrivals per run | $3 \times 10^5$ | Heap-based DES |
| Replications (validation) | 5 | Seeds 0–4 |
| Replications (LoS study) | 4 | Seeds 0–3 |
| Confidence interval | 95%: $\bar{B} \pm 1.96\hat{\sigma}/\sqrt{R}$ | Per replication |
| Validation criterion | $\|B_r^{\text{anal}} - B_r^{\text{sim}}\| \le 1.5\,\text{pp}$ | All classes |
| LoS insensitivity criterion | Relative difference $\le 1\%$ | All 72 combinations |

---

## Requirements

```
Python >= 3.11
numpy
scipy
matplotlib
pandas
simpy
```

Install all dependencies:

```bash
pip install numpy scipy matplotlib pandas simpy
```

---

## Usage

### 1. Run the sensitivity sweep (Figs 1–2, Table 6, policy charts)

```bash
python exp34_sensitivity.py
```

Output figures are saved to `figures/`.

### 2. Run the MIMIC-IV validation (Figs 4–5)

```bash
python exp35_validation.py
```

Uses the MIMIC-IV MICU parameters fitted via two-moment matching (hardcoded in the script, see paper Table 4).

### 3. Run the LoS insensitivity study (Fig 6)

```bash
python exp36_los_3class.py
```

Tests 6 LoS distributions × 4 $(\rho, z)$ settings × 3 classes = 72 combinations.

### 4. Regenerate individual figures

```bash
python fix_figures.py           # Heatmap + policy chart (Figs 1, 4)
python fix_pareto_b3.py         # Pareto frontier (Fig 3)
python gen_fig2_burstiness_penalty.py  # Burstiness penalty (Fig 2)
```

### 5. Use the core library directly

```python
from core import three_class_blocking, jain_index

# Compute blocking probabilities under Poisson arrivals
n, k1, k2 = 15, 3, 2
rho1, rho2, rho3 = 4.5, 2.7, 1.8
B1, B2, B3 = three_class_blocking(n, k1, k2, rho1, rho2, rho3)
J = jain_index(B1, B2, B3)

print(f"B1={B1:.4f}, B2={B2:.4f}, B3={B3:.4f}, Jain={J:.4f}")
```

```python
from fast_sim import fast_sim_three_class

# Validate via DES
B1_sim, B2_sim, B3_sim = fast_sim_three_class(
    n=15, k1=3, k2=2,
    lam1=4.5, lam2=2.7, lam3=1.8,
    mu1=1.0, mu2=1.0, mu3=1.0,
    los_dist='exp',        # 'exp', 'erlang2', 'erlang5', 'weibull05', 'weibull2', 'lognormal'
    n_arrivals=300_000,
    seed=0
)
```

---

## Data

The **MIMIC-IV Medical ICU (MICU)** dataset used for parameter fitting and validation is publicly available at:

> Johnson, A. et al. MIMIC-IV (version 2.2). PhysioNet. https://physionet.org/content/mimiciv/

To access the data, you need a PhysioNet account and must complete the required training. The fitted IPP parameters (Table 4 in the paper) are hardcoded directly in `exp35_validation.py` and do not require downloading the raw dataset to reproduce the figures.

---

## Key Results

| Metric | Result |
|---|---|
| IPP fit accuracy (mean & variance) | Deviation < 0.1% on MIMIC-IV |
| Analytical vs. simulation (validation) | **100%** pass rate at ±1.5 pp criterion |
| LoS insensitivity | **100%** pass rate across all 72 combinations |
| Jain fairness index at optimal policy | $J \ge 0.999$ in high-load region |
| Max burstiness penalty $\Delta B_1$ | 6.6 pp at $(\rho=0.95, z=5)$ |

---

## Citation

If you use this code, please cite:

```bibtex
@article{tian2026icu,
  title   = {Multi-Class {ICU} Bed Reservation under Bursty Arrivals:
             A Generalized Loss-Model Framework with Fairness Optimization},
  author  = {Tian, Wei and Wang, Anqi and Zhang, Hanzhi and Wu, Jingjin},
  journal = {Mathematics},
  year    = {2026},
  note    = {Under revision}
}
```

---

## License

This code is released for academic use. See `LICENSE` for details.

