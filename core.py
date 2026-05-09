"""
core.py — Analytical and simulation core for 3-class ICU model.
Covers:
  - Three-class Poisson blocking probabilities (product-form)
  - Two-class Poisson blocking probabilities (for 3.5 validation)
  - IPP parameter fitting via two-moment matching
  - Discrete-event simulation (SimPy) for validation
  - Jain fairness index
"""

import numpy as np
try:
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
except ImportError:
    sparse = None
    spsolve = None
from itertools import product as iproduct
import random
try:
    import simpy
except ImportError:
    simpy = None

# ─────────────────────────────────────────────
# 1.  THREE-CLASS POISSON BLOCKING (product form)
# ─────────────────────────────────────────────

def three_class_blocking(n, k1, k2, rho1, rho2, rho3):
    """
    Compute B1, B2, B3 for the three-class coordinate-threshold model.
    State space: (i,j,l) with i+j+l<=n, j<=n-k1, l<=n-k1-k2.
    """
    from math import factorial, log
    # Work in log-space for numerical stability
    def log_term(i, j, l):
        return i*np.log(rho1+1e-300) - np.sum(np.log(np.arange(1,i+1)+1e-300)) if i>0 else 0 \
             + j*np.log(rho2+1e-300) - np.sum(np.log(np.arange(1,j+1)+1e-300)) if j>0 else 0 \
             + l*np.log(rho3+1e-300) - np.sum(np.log(np.arange(1,l+1)+1e-300)) if l>0 else 0

    # Build factorial arrays
    fac = np.zeros(n+2)
    fac[0] = 0.0
    for x in range(1, n+2):
        fac[x] = fac[x-1] + np.log(x)

    def w(i, j, l):
        v = 0.0
        if i > 0: v += i*np.log(rho1+1e-300) - fac[i]
        if j > 0: v += j*np.log(rho2+1e-300) - fac[j]
        if l > 0: v += l*np.log(rho3+1e-300) - fac[l]
        return v

    j_max = n - k1
    l_max = n - k1 - k2

    states = [(i,j,l) for i in range(n+1)
                      for j in range(j_max+1)
                      for l in range(l_max+1)
                      if i+j+l <= n]

    if not states:
        return np.nan, np.nan, np.nan

    log_weights = np.array([w(i,j,l) for i,j,l in states])
    # Normalise
    log_max = log_weights.max()
    weights = np.exp(log_weights - log_max)
    G = weights.sum()

    G1 = sum(weights[k] for k,(i,j,l) in enumerate(states) if i+j+l == n)
    G2 = sum(weights[k] for k,(i,j,l) in enumerate(states) if j==j_max or i+j+l==n)
    G3 = sum(weights[k] for k,(i,j,l) in enumerate(states) if l==l_max or i+j+l==n)

    return G1/G, G2/G, G3/G


def two_class_blocking(n, k, rho1, rho2):
    """Two-class product-form blocking."""
    from math import factorial
    fac = np.zeros(n+2)
    for x in range(1,n+2):
        fac[x] = fac[x-1] + np.log(x)

    def w(i,j):
        v = 0.0
        if i>0: v += i*np.log(rho1+1e-300) - fac[i]
        if j>0: v += j*np.log(rho2+1e-300) - fac[j]
        return v

    states = [(i,j) for i in range(n+1) for j in range(n-k+1) if i+j<=n]
    log_weights = np.array([w(i,j) for i,j in states])
    log_max = log_weights.max()
    weights = np.exp(log_weights - log_max)
    G = weights.sum()

    G1 = sum(weights[m] for m,(i,j) in enumerate(states) if i+j==n)
    G2 = sum(weights[m] for m,(i,j) in enumerate(states) if j==n-k or i+j==n)
    return G1/G, G2/G


def jain_index(B1, B2, B3=None):
    if B3 is None:
        vals = np.array([B1, B2])
    else:
        vals = np.array([B1, B2, B3])
    return vals.sum()**2 / (len(vals) * (vals**2).sum() + 1e-300)


# ─────────────────────────────────────────────
# 2.  IPP PARAMETER FITTING (two-moment matching)
# ─────────────────────────────────────────────

def erlang_b(rho, n):
    """Erlang-B formula, numerically stable."""
    b = 1.0
    for i in range(1, int(n)+1):
        b = rho * b / (i + rho * b)
    return b


def fit_ipp(mean_interarrival, var_interarrival, n_beds=11):
    """
    Fit IPP (lambda, omega, gamma) from inter-arrival mean and variance.
    Uses two-moment matching via Kosten / equivalent random method.
    Returns (lambda_, omega, gamma) and effective mean rate.
    """
    mu_a = mean_interarrival          # mean inter-arrival
    sig2_a = var_interarrival         # variance
    m = 1.0 / mu_a                    # mean arrival rate
    z = sig2_a / mu_a**2              # peakedness (= CoV^2 of inter-arrival * mean_rate ... )
    # peakedness z = var(N(t))/mean(N(t)) for a unit-time window
    # For IPP: z = 1 + lambda^2 * omega / (gamma*(omega+gamma)^2) ... 
    # We use the simpler approach: treat z as index of dispersion
    # z > 1 => overdispersed (bursty)
    if z <= 1.0:
        z = 1.01   # clip to just above Poisson

    # Kosten equivalent random: find (a, x) such that
    #   m = a * B(a,x),  z = 1 - m + a/(x+m+1-a)
    from scipy.optimize import brentq
    def equations(a_val):
        x_val = a_val*(m+z)/(m+z-1) - m - 1
        if x_val < 0: return 1e9
        lhs = a_val * erlang_b(a_val, x_val)
        return lhs - m

    try:
        a0 = m*z + 3*z*(z-1)
        a = brentq(equations, 1e-4, max(a0*10, 100), xtol=1e-8)
        x = a*(m+z)/(m+z-1) - m - 1
    except:
        a = m; x = n_beds

    B  = erlang_b(a, x)
    B1 = erlang_b(a, x+1)
    B2 = erlang_b(a, x+2)

    d0 = B
    d1 = (1/a) * (d0**(-1)) / (B1**(-1) - B**(-1)) if abs(B1-B)>1e-12 else d0
    d2 = (2/a**2) * (d0**(-1)*d1**(-1)) / (B2**(-1) - 2*B1**(-1) + B**(-1)) if abs(B2-2*B1+B)>1e-12 else d1

    omega = d0/a * (a - m*d1) / (d1 - d0) if abs(d1-d0)>1e-12 else m
    gamma = omega/a * (a - m*d0) / d0 if d0 > 1e-12 else m
    lambda_ = a * (d2*(d1-d0) - d0*(d2-d1)) / ((d1-d0)-(d2-d1)) if abs((d1-d0)-(d2-d1))>1e-12 else m

    # Clamp to positive
    lambda_ = max(lambda_, m*1.001)
    omega   = max(omega, 1e-4)
    gamma   = max(gamma, 1e-4)

    return lambda_, omega, gamma


# ─────────────────────────────────────────────
# 3.  SIMULATION — THREE-CLASS (Poisson arrivals, configurable LoS)
# ─────────────────────────────────────────────

def simulate_three_class(n, k1, k2, lambda1, lambda2, lambda3,
                          mu1, mu2, mu3,
                          los_dist='exp', los_cv=1.0,
                          T=500_000, seed=42):
    """
    Discrete-event simulation for three-class ICU.
    los_dist: 'exp', 'erlang2', 'erlang5', 'weibull05', 'weibull2', 'lognormal'
    los_cv: coefficient of variation (ignored if dist determines it)
    Returns (B1_sim, B2_sim, B3_sim).
    """
    rng = np.random.default_rng(seed)

    def sample_los(mu, dist, cv):
        if dist == 'exp':
            return rng.exponential(1/mu)
        elif dist == 'erlang2':
            return rng.gamma(2, 1/(2*mu))
        elif dist == 'erlang5':
            return rng.gamma(5, 1/(5*mu))
        elif dist == 'weibull05':
            # shape=0.5, scale = mean/Gamma(1+1/k)
            k = 0.5
            scale = (1/mu) / np.math.gamma(1+1/k)
            return rng.weibull(k) * scale
        elif dist == 'weibull2':
            k = 2.0
            scale = (1/mu) / np.math.gamma(1+1/k)
            return rng.weibull(k) * scale
        elif dist == 'lognormal':
            # mean=1/mu, cv configurable
            sigma2 = np.log(1 + cv**2)
            mu_ln = np.log(1/mu) - sigma2/2
            return rng.lognormal(mu_ln, np.sqrt(sigma2))
        else:
            return rng.exponential(1/mu)

    env = simpy.Environment()
    beds = simpy.Resource(env, capacity=n)
    j_max = n - k1   # Class-2 cap
    l_max = n - k1 - k2  # Class-3 cap

    # Occupancy counters
    occ = [0, 0, 0]  # [i, j, l]
    stats = {'arr': [0,0,0], 'blocked': [0,0,0]}

    def patient(cls_idx, mu, dist, cv):
        stats['arr'][cls_idx] += 1
        i, j, l = occ
        s = i+j+l
        # Check blocking
        blocked = False
        if s >= n:
            blocked = True
        elif cls_idx == 1 and j >= j_max:
            blocked = True
        elif cls_idx == 2 and l >= l_max:
            blocked = True
        if blocked:
            stats['blocked'][cls_idx] += 1
            return
        # Admit
        occ[cls_idx] += 1
        los = sample_los(mu, dist, cv)
        yield env.timeout(los)
        occ[cls_idx] -= 1

    def arrivals(cls_idx, lam, mu, dist, cv):
        while True:
            yield env.timeout(rng.exponential(1/lam))
            env.process(patient(cls_idx, mu, dist, cv))

    env.process(arrivals(0, lambda1, mu1, los_dist, los_cv))
    env.process(arrivals(1, lambda2, mu2, los_dist, los_cv))
    env.process(arrivals(2, lambda3, mu3, los_dist, los_cv))
    env.run(until=T)

    B = [stats['blocked'][r] / max(stats['arr'][r], 1) for r in range(3)]
    return B[0], B[1], B[2]


def simulate_two_class(n, k, lambda1, lambda2, mu1, mu2,
                        los_dist='exp', los_cv=1.0, T=500_000, seed=42):
    """Two-class DES simulation."""
    rng = np.random.default_rng(seed)

    def sample_los(mu, dist, cv):
        if dist == 'exp':
            return rng.exponential(1/mu)
        elif dist == 'erlang2':
            return rng.gamma(2, 1/(2*mu))
        elif dist == 'erlang5':
            return rng.gamma(5, 1/(5*mu))
        elif dist == 'weibull05':
            k_sh = 0.5
            import math
            scale = (1/mu) / math.gamma(1+1/k_sh)
            return rng.weibull(k_sh) * scale
        elif dist == 'weibull2':
            k_sh = 2.0
            import math
            scale = (1/mu) / math.gamma(1+1/k_sh)
            return rng.weibull(k_sh) * scale
        elif dist == 'lognormal':
            sigma2 = np.log(1 + cv**2)
            mu_ln = np.log(1/mu) - sigma2/2
            return rng.lognormal(mu_ln, np.sqrt(sigma2))
        else:
            return rng.exponential(1/mu)

    env = simpy.Environment()
    occ = [0, 0]
    stats = {'arr': [0,0], 'blocked': [0,0]}

    def patient(cls_idx, mu, dist, cv):
        stats['arr'][cls_idx] += 1
        i, j = occ
        blocked = False
        if i+j >= n:
            blocked = True
        elif cls_idx == 1 and j >= n-k:
            blocked = True
        if blocked:
            stats['blocked'][cls_idx] += 1
            return
        occ[cls_idx] += 1
        yield env.timeout(sample_los(mu, dist, cv))
        occ[cls_idx] -= 1

    def arrivals(cls_idx, lam, mu, dist, cv):
        while True:
            yield env.timeout(rng.exponential(1/lam))
            env.process(patient(cls_idx, mu, dist, cv))

    env.process(arrivals(0, lambda1, mu1, los_dist, los_cv))
    env.process(arrivals(1, lambda2, mu2, los_dist, los_cv))
    env.run(until=T)

    B = [stats['blocked'][r] / max(stats['arr'][r],1) for r in range(2)]
    return B[0], B[1]


print("core.py loaded OK")
