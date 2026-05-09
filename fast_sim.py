"""
Fast simulation via Monte Carlo event stepping (NumPy-based, no SimPy).
Much faster than SimPy for large T — uses numpy random generator.
"""
import numpy as np

def fast_sim_two_class(n, k, lam1, lam2, mu1, mu2,
                        los_dist='exp', los_cv=1.0,
                        n_arrivals=200_000, seed=42):
    """
    Fast event-driven simulation. Tracks occupancy via a simple array.
    Returns (B1, B2, arr1, arr2, blk1, blk2).
    """
    rng = np.random.default_rng(seed)
    import math

    def sample_los_batch(n_samp, mu, dist, cv):
        mean = 1/mu
        if dist == 'exp':
            return rng.exponential(mean, n_samp)
        elif dist == 'erlang2':
            return rng.gamma(2, mean/2, n_samp)
        elif dist == 'erlang5':
            return rng.gamma(5, mean/5, n_samp)
        elif dist == 'weibull05':
            k_sh = 0.5
            scale = mean / math.gamma(1 + 1/k_sh)
            return rng.weibull(k_sh, n_samp) * scale
        elif dist == 'weibull2':
            k_sh = 2.0
            scale = mean / math.gamma(1 + 1/k_sh)
            return rng.weibull(k_sh, n_samp) * scale
        elif dist == 'lognormal':
            sigma2 = np.log(1 + cv**2)
            mu_ln  = np.log(mean) - sigma2/2
            return rng.lognormal(mu_ln, np.sqrt(sigma2), n_samp)
        else:
            return rng.exponential(mean, n_samp)

    # Pre-generate inter-arrivals and LoS
    n_total = n_arrivals
    # Class assignment: proportion lam1/(lam1+lam2)
    p1 = lam1 / (lam1 + lam2)
    classes = (rng.random(n_total) > p1).astype(int)  # 0=class1, 1=class2
    # Inter-arrivals: total process rate
    lam_tot = lam1 + lam2
    ia_times = rng.exponential(1/lam_tot, n_total)
    arr_times = np.cumsum(ia_times)

    # LoS for each arrival
    los_arr = np.empty(n_total)
    idx1 = classes == 0; idx2 = classes == 1
    los_arr[idx1] = sample_los_batch(idx1.sum(), mu1, los_dist, los_cv)
    los_arr[idx2] = sample_los_batch(idx2.sum(), mu2, los_dist, los_cv)
    dep_times = arr_times + los_arr

    # Process events
    occ1 = 0; occ2 = 0
    arr_c = [0,0]; blk_c = [0,0]

    # Use a min-heap for departure events
    import heapq
    heap = []  # (dep_time, class_idx)

    for evt_i in range(n_total):
        t_arr = arr_times[evt_i]
        cls   = classes[evt_i]

        # Process all departures before this arrival
        while heap and heap[0][0] <= t_arr:
            _, c = heapq.heappop(heap)
            if c == 0: occ1 -= 1
            else:      occ2 -= 1

        arr_c[cls] += 1
        # Check admission
        blocked = False
        if occ1 + occ2 >= n:
            blocked = True
        elif cls == 1 and occ2 >= n - k:
            blocked = True

        if blocked:
            blk_c[cls] += 1
        else:
            if cls == 0: occ1 += 1
            else:        occ2 += 1
            heapq.heappush(heap, (dep_times[evt_i], cls))

    B1 = blk_c[0] / max(arr_c[0], 1)
    B2 = blk_c[1] / max(arr_c[1], 1)
    return B1, B2


def fast_sim_three_class(n, k1, k2, lam1, lam2, lam3, mu1, mu2, mu3,
                          los_dist='exp', los_cv=1.0,
                          n_arrivals=200_000, seed=42):
    rng = np.random.default_rng(seed)
    import math, heapq

    def sample_los_batch(n_samp, mu, dist, cv):
        mean = 1/mu
        if dist=='exp':     return rng.exponential(mean, n_samp)
        elif dist=='erlang2': return rng.gamma(2, mean/2, n_samp)
        elif dist=='erlang5': return rng.gamma(5, mean/5, n_samp)
        elif dist=='weibull05':
            k_sh=0.5; sc=mean/math.gamma(1+1/k_sh)
            return rng.weibull(k_sh, n_samp)*sc
        elif dist=='weibull2':
            k_sh=2.0; sc=mean/math.gamma(1+1/k_sh)
            return rng.weibull(k_sh, n_samp)*sc
        elif dist=='lognormal':
            s2=np.log(1+cv**2); ml=np.log(mean)-s2/2
            return rng.lognormal(ml, np.sqrt(s2), n_samp)
        else: return rng.exponential(mean, n_samp)

    n_total = n_arrivals
    lam_tot = lam1+lam2+lam3
    p1=lam1/lam_tot; p12=(lam1+lam2)/lam_tot
    r = rng.random(n_total)
    classes = np.where(r<p1, 0, np.where(r<p12, 1, 2))
    ia = rng.exponential(1/lam_tot, n_total)
    arr_times = np.cumsum(ia)
    los_arr = np.empty(n_total)
    for c, mu, dist_str in [(0,mu1,los_dist),(1,mu2,los_dist),(2,mu3,los_dist)]:
        idxc = classes==c
        if idxc.any():
            los_arr[idxc] = sample_los_batch(idxc.sum(), mu, dist_str, los_cv)
    dep_times = arr_times + los_arr

    occ = [0,0,0]
    arr_c = [0,0,0]; blk_c = [0,0,0]
    heap = []

    j_max = n-k1; l_max = n-k1-k2

    for evt_i in range(n_total):
        t_arr = arr_times[evt_i]
        cls   = int(classes[evt_i])
        while heap and heap[0][0] <= t_arr:
            _, c = heapq.heappop(heap)
            occ[c] -= 1
        arr_c[cls] += 1
        s = occ[0]+occ[1]+occ[2]
        blocked = False
        if s >= n: blocked=True
        elif cls==1 and occ[1]>=j_max: blocked=True
        elif cls==2 and occ[2]>=l_max: blocked=True
        if blocked:
            blk_c[cls]+=1
        else:
            occ[cls]+=1
            heapq.heappush(heap,(dep_times[evt_i],cls))

    return [blk_c[r]/max(arr_c[r],1) for r in range(3)]


if __name__=='__main__':
    import time
    t=time.time()
    B1,B2=fast_sim_two_class(11,2,1.2,0.8,5.7,1.5,n_arrivals=50000,seed=0)
    print(f'Two-class test: {time.time()-t:.2f}s  B1={B1:.4f} B2={B2:.4f}')
    t=time.time()
    Bs=fast_sim_three_class(15,3,1,3.5,2.1,1.4,1.0,1.0,1.0,n_arrivals=50000,seed=0)
    print(f'Three-class test: {time.time()-t:.2f}s  B1={Bs[0]:.4f} B2={Bs[1]:.4f} B3={Bs[2]:.4f}')
