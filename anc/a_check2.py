# Independent cross-check of the exhaustive search (different normalisation, no
# parity/2-adic shortcuts): D = {0 < x_1 < ... < x_{R-1}}, every x_i a positive
# divisor of tau, all differences dividing tau, condition (*) tested by counting
# residue classes modulo every prime power dividing tau.
# usage: python a_check2.py R k_lo k_hi threads
import sys, time
import numpy as np
from numba import njit, prange, set_num_threads
from a_search import bfac, make_spf

@njit(cache=True)
def star_direct(D, t, primes, exps, npr):
    for s in range(npr):
        p = primes[s]
        q = 1
        for l in range(exps[s]):
            q *= p
            multi = 0
            for i in range(t):
                ri = D[i] % q
                first = True
                cnt = 0
                for j in range(t):
                    if D[j] % q == ri:
                        if j < i:
                            first = False
                        cnt += 1
                if first and cnt >= 2:
                    multi += 1
            if multi > 1:
                return False
    return True

@njit(cache=True)
def search2(tau, primes, exps, npr, R, out):
    divs = np.empty(200000, dtype=np.int64)
    n = 1
    divs[0] = 1
    for s in range(npr):
        p = primes[s]
        m = n
        pk = 1
        for _ in range(exps[s]):
            pk *= p
            for i in range(m):
                divs[n] = divs[i] * pk
                n += 1
    dv = np.sort(divs[:n])
    need = R - 1
    # neighbour lists (later neighbours only)
    cnts = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            if tau % (dv[j] - dv[i]) == 0:
                cnts[i] += 1
    start = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        start[i + 1] = start[i] + cnts[i]
    nbr = np.empty(start[n], dtype=np.int64)
    pos = start[:n].copy()
    for i in range(n):
        for j in range(i + 1, n):
            if tau % (dv[j] - dv[i]) == 0:
                nbr[pos[i]] = j
                pos[i] += 1
    D = np.zeros(R, dtype=np.int64)
    chosen = np.zeros(need, dtype=np.int64)
    ptr = np.zeros(need, dtype=np.int64)
    for v0 in range(n):
        if cnts[v0] < need - 1:
            continue
        chosen[0] = v0
        D[1] = dv[v0]
        depth = 1
        ptr[1] = start[v0]
        while depth >= 1:
            if ptr[depth] >= start[chosen[depth - 1] + 1]:
                depth -= 1
                continue
            c = nbr[ptr[depth]]
            ptr[depth] += 1
            ok = True
            for s in range(depth - 1):
                if tau % (dv[c] - dv[chosen[s]]) != 0:
                    ok = False
                    break
            if not ok:
                continue
            D[depth + 1] = dv[c]
            if not star_direct(D, depth + 2, primes, exps, npr):
                continue
            chosen[depth] = c
            if depth == need - 1:
                for s in range(R):
                    out[s] = D[s]
                return 1
            depth += 1
            ptr[depth] = start[c]
    return 0

@njit(parallel=True, cache=True)
def scan2(R, bp, be, nb_, spf, k_lo, k_hi, res, outs):
    bval = 1
    for t in range(nb_):
        for _ in range(be[t]):
            bval *= bp[t]
    for k in prange(k_lo, k_hi):
        primes = np.zeros(16, dtype=np.int64)
        exps = np.zeros(16, dtype=np.int64)
        npr = nb_
        for t in range(nb_):
            primes[t] = bp[t]
            exps[t] = be[t]
        x = k
        while x > 1:
            p = spf[x]
            e = 0
            while x % p == 0:
                x //= p
                e += 1
            f = -1
            for t in range(npr):
                if primes[t] == p:
                    f = t
            if f >= 0:
                exps[f] += e
            else:
                primes[npr] = p
                exps[npr] = e
                npr += 1
        out = np.zeros(R, dtype=np.int64)
        r = search2(bval * k, primes, exps, npr, R, out)
        res[k - k_lo] = r
        if r == 1:
            for t in range(R):
                outs[k - k_lo, t] = out[t]

if __name__ == "__main__":
    R = int(sys.argv[1]); k_lo = int(sys.argv[2]); k_hi = int(sys.argv[3]); th = int(sys.argv[4])
    set_num_threads(th)
    bf = bfac(R)
    bp = np.array(sorted(bf), dtype=np.int64)
    be = np.array([bf[p] for p in sorted(bf)], dtype=np.int64)
    b = 1
    for p, e in bf.items():
        b *= p ** e
    spf = make_spf(k_hi + 1)
    t0 = time.time()
    lo = k_lo
    while lo < k_hi:
        hi = min(lo + 2000, k_hi)
        res = np.zeros(hi - lo, dtype=np.int64)
        outs = np.zeros((hi - lo, R), dtype=np.int64)
        scan2(R, bp, be, len(bp), spf, lo, hi, res, outs)
        for h in np.nonzero(res == 1)[0]:
            print("HIT k", lo + h, "tau", b * (lo + int(h)), "D", list(map(int, outs[h])), flush=True)
        print("done", lo, hi, "t=%.1f" % (time.time() - t0), flush=True)
        lo = hi
