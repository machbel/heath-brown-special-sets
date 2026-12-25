# Referee's independent exhaustive search for a(R) = min tau(D) over (*)-sets with R elements.
#
# Normalisation (different from both programs under review):
#   Let D satisfy (*) with tau(D) = tau exactly, e2 = v_2(tau).  By Lemma 9 of the
#   preprint the deepest 2-adic level set has exactly two elements {x, y} and
#   v_2(x - y) = e2.  Translate x to 0 and reflect so that u = y - x > 0.  Then
#       D = {0, u} u W,   u a positive divisor of tau with v_2(u) = e2,
#       every w in W is +-(divisor of tau) with v_2(w) < e2, (w - u) | tau,
#       the valuations v_2(w), w in W, are pairwise distinct
#   (level sets of 2 shrink by at most one element per level).
#   For each tau = b(R) k we enumerate every such configuration whose pairwise
#   differences all divide tau, and test (*) by counting residue classes modulo
#   every prime power dividing tau (definition of (*), no shortcut).
#   If some (*)-set has tau(D) = b(R) k, this search finds a set at that k.
#   Hence "no hit for k < k0" proves a(R) >= b(R) k0.
#
# usage: python ref_a_search.py R k_lo k_hi threads
import sys, time
import numpy as np
from numba import njit, prange, set_num_threads

def bfac(R):
    f = {}
    for p in range(2, R):
        if all(p % q for q in range(2, int(p ** 0.5) + 1)):
            e = (R - 2) // (p - 1)
            if e > 0:
                f[p] = e
    return f

@njit(cache=True)
def star_classes(D, t, primes, exps, npr):
    # (*) by definition, for the prime powers dividing tau
    res = np.empty(t, dtype=np.int64)
    for s in range(npr):
        p = primes[s]
        q = 1
        for l in range(exps[s]):
            q *= p
            for i in range(t):
                r = D[i] % q
                if r < 0:
                    r += q
                res[i] = r
            big = 0
            for i in range(t):
                seen = False
                for j in range(i):
                    if res[j] == res[i]:
                        seen = True
                        break
                if seen:
                    continue
                c = 0
                for j in range(i + 1, t):
                    if res[j] == res[i]:
                        c += 1
                if c >= 1:
                    big += 1
            if big > 1:
                return False
    return True

@njit(cache=True)
def search_tau(tau, primes, exps, npr, R, out):
    MAXD = 60000
    divs = np.empty(MAXD, dtype=np.int64)
    n = 1
    divs[0] = 1
    e2 = 0
    for s in range(npr):
        p = primes[s]
        if p == 2:
            e2 = exps[s]
        m = n
        pk = 1
        for _ in range(exps[s]):
            pk *= p
            for i in range(m):
                if n >= MAXD:
                    return -1
                divs[n] = divs[i] * pk
                n += 1
    if e2 == 0:
        return 0
    two = np.int64(1) << e2
    # W: signed divisors with v2 < e2 ; U: positive divisors with v2 == e2
    wv = np.empty(2 * n, dtype=np.int64)
    w2 = np.empty(2 * n, dtype=np.int64)
    nw = 0
    us = np.empty(n, dtype=np.int64)
    nu = 0
    for i in range(n):
        d = divs[i]
        if d % two == 0:
            us[nu] = d
            nu += 1
        else:
            v = 0
            x = d
            while x % 2 == 0:
                x //= 2
                v += 1
            wv[nw] = d; w2[nw] = v; nw += 1
            wv[nw] = -d; w2[nw] = v; nw += 1
    need = R - 2
    D = np.zeros(R, dtype=np.int64)
    if need == 0:
        if nu > 0:
            D[1] = us[0]
            if star_classes(D, 2, primes, exps, npr):
                out[0] = 0; out[1] = us[0]
                return 1
        return 0
    lists = np.empty((need + 1, nw), dtype=np.int64)
    lens = np.zeros(need + 1, dtype=np.int64)
    pos = np.zeros(need + 1, dtype=np.int64)
    seen2 = np.zeros(64, dtype=np.int64)
    for iu in range(nu):
        u = us[iu]
        c0 = 0
        for j in range(64):
            seen2[j] = 0
        nd2 = 0
        for i in range(nw):
            df = wv[i] - u
            if df < 0:
                df = -df
            if tau % df == 0:
                lists[0, c0] = i
                c0 += 1
                if seen2[w2[i]] == 0:
                    seen2[w2[i]] = 1
                    nd2 += 1
        if nd2 < need:
            continue
        lens[0] = c0
        D[0] = 0
        D[1] = u
        depth = 0
        pos[0] = 0
        while depth >= 0:
            if lens[depth] - pos[depth] < need - depth:
                depth -= 1
                continue
            c = lists[depth, pos[depth]]
            pos[depth] += 1
            x = wv[c]
            D[depth + 2] = x
            if not star_classes(D, depth + 3, primes, exps, npr):
                continue
            if depth == need - 1:
                for t in range(R):
                    out[t] = D[t]
                return 1
            # build next list: later candidates, adjacent to x, different v2
            m = 0
            for a in range(pos[depth], lens[depth]):
                i = lists[depth, a]
                if w2[i] == w2[c]:
                    continue
                df = wv[i] - x
                if df < 0:
                    df = -df
                if tau % df == 0:
                    lists[depth + 1, m] = i
                    m += 1
            if m >= need - depth - 1:
                depth += 1
                lens[depth] = m
                pos[depth] = 0
    return 0

@njit(parallel=True, cache=True)
def scan(R, bp, be, nb_, spf, k_lo, k_hi, res, outs):
    bval = 1
    for t in range(nb_):
        for _ in range(be[t]):
            bval *= bp[t]
    for k in prange(k_lo, k_hi):
        primes = np.zeros(24, dtype=np.int64)
        exps = np.zeros(24, dtype=np.int64)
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
        r = search_tau(bval * k, primes, exps, npr, R, out)
        res[k - k_lo] = r
        if r == 1:
            for t in range(R):
                outs[k - k_lo, t] = out[t]

def make_spf(n):
    spf = list(range(n + 1))
    p = 2
    while p * p <= n:
        if spf[p] == p:
            for q in range(p * p, n + 1, p):
                if spf[q] == q:
                    spf[q] = p
        p += 1
    return np.array(spf, dtype=np.int64)

if __name__ == "__main__":
    R = int(sys.argv[1]); k_lo = int(sys.argv[2]); k_hi = int(sys.argv[3]); th = int(sys.argv[4])
    chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
    stop_first = len(sys.argv) > 6
    set_num_threads(th)
    bf = bfac(R)
    bp = np.array(sorted(bf), dtype=np.int64)
    be = np.array([bf[p] for p in sorted(bf)], dtype=np.int64)
    b = 1
    for p, e in bf.items():
        b *= p ** e
    print("R", R, "b(R)", b, bf, "k in [%d,%d)" % (k_lo, k_hi), flush=True)
    spf = make_spf(k_hi + 1)
    t0 = time.time()
    lo = k_lo
    nh = 0
    while lo < k_hi:
        hi = min(lo + chunk, k_hi)
        res = np.zeros(hi - lo, dtype=np.int64)
        outs = np.zeros((hi - lo, R), dtype=np.int64)
        scan(R, bp, be, len(bp), spf, lo, hi, res, outs)
        for h in np.nonzero(res < 0)[0]:
            print("OVERFLOW k", lo + int(h), flush=True)
        for h in np.nonzero(res == 1)[0]:
            nh += 1
            print("HIT k", lo + int(h), "tau", b * (lo + int(h)), "D", list(map(int, outs[h])), flush=True)
        print("done [%d,%d) t=%.1f" % (lo, hi, time.time() - t0), flush=True)
        lo = hi
        if stop_first and nh:
            break
