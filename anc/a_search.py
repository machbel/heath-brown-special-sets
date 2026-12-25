# Exhaustive search for a(R) = min tau over special sets with R elements.
#
# Method (see REPORT.md, Section C):
#   A minimiser D (set of differences, condition (*)) can be taken with gcd 1 and,
#   after translation, D = {0} u X with X a set of R-1 odd numbers, each +-(a divisor of tau) = tau(D).
#   tau is a multiple of b(R) = prod_{p<R} p^(ceil((R-1)/(p-1))-1).
#   For each tau = b(R)*k we search for an (R-1)-clique among the odd divisors of
#   tau (edge x~y iff (y-x) | tau) such that {0} u X satisfies (*).
#   Scanning k upward, the first hit is a(R).
#
# usage: python a_search.py R k_lo k_hi [threads]
import sys, math, time
import numpy as np
from numba import njit, prange, set_num_threads

MAXP = 16      # max number of distinct primes of tau
MAXN = 4096    # max number of positive odd divisors handled


def bfac(R):
    f = {}
    for p in range(2, R):
        if all(p % q for q in range(2, int(p ** 0.5) + 1)):
            e = -(-(R - 1) // (p - 1)) - 1
            if e > 0:
                f[p] = e
    return f


@njit(cache=True)
def vp(x, p, cap):
    v = 0
    while v < cap and x % p == 0:
        x //= p
        v += 1
    return v


@njit(cache=True)
def star_ok(D, R, primes, exps, npr):
    # condition (*) for the set D (all differences divide tau):
    # for each p there is ell with v_p(d_i-d_j) = min(ell_i, ell_j).
    V = np.zeros((R, R), dtype=np.int64)
    ell = np.zeros(R, dtype=np.int64)
    for t in range(npr):
        p = primes[t]
        e = exps[t]
        for i in range(R):
            ell[i] = 0
        for i in range(R):
            for j in range(i + 1, R):
                d = D[i] - D[j]
                if d < 0:
                    d = -d
                v = vp(d, p, e + 1)
                V[i, j] = v
                V[j, i] = v
                if v > ell[i]:
                    ell[i] = v
                if v > ell[j]:
                    ell[j] = v
        for i in range(R):
            for j in range(i + 1, R):
                m = ell[i] if ell[i] < ell[j] else ell[j]
                if V[i, j] != m:
                    return False
    return True


@njit(cache=True)
def popcnt(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def search_tau(tau, primes, exps, npr, R, out):
    # returns 1 and fills out[0:R] if a valid D exists with all differences | tau
    # odd divisors
    divs = np.empty(MAXN, dtype=np.int64)
    n = 1
    divs[0] = 1
    for t in range(npr):
        p = primes[t]
        if p == 2:
            continue
        e = exps[t]
        m = n
        pk = 1
        for _ in range(e):
            pk *= p
            for i in range(m):
                if n >= MAXN:
                    return -1
                divs[n] = divs[i] * pk
                n += 1
    need = R - 1
    if 2 * n < need:
        return 0
    dvp = np.sort(divs[:n])
    n0 = n
    n = 2 * n0
    dv = np.empty(n, dtype=np.int64)
    for i in range(n0):
        dv[i] = dvp[i]
        dv[n0 + i] = -dvp[i]
    # adjacency on signed odd divisors
    adj = np.zeros((n, n), dtype=np.uint8)
    deg = np.zeros(n, dtype=np.int64)
    for i in range(n0):
        x = dvp[i]
        for j in range(i + 1, n0):
            if tau % (dvp[j] - x) == 0:
                adj[i, j] = 1
                adj[j, i] = 1
                adj[n0 + i, n0 + j] = 1
                adj[n0 + j, n0 + i] = 1
                deg[i] += 1
                deg[j] += 1
                deg[n0 + i] += 1
                deg[n0 + j] += 1
        for j in range(n0):
            if tau % (dvp[j] + x) == 0:
                adj[i, n0 + j] = 1
                adj[n0 + j, i] = 1
                deg[i] += 1
                deg[n0 + j] += 1
    # k-core pruning: need degree >= need-1
    alive = np.ones(n, dtype=np.uint8)
    stack = np.empty(n, dtype=np.int64)
    sp = 0
    for i in range(n):
        if deg[i] < need - 1:
            alive[i] = 0
            stack[sp] = i
            sp += 1
    while sp > 0:
        sp -= 1
        i = stack[sp]
        for j in range(n):
            if adj[i, j] and alive[j]:
                deg[j] -= 1
                if deg[j] < need - 1:
                    alive[j] = 0
                    stack[sp] = j
                    sp += 1
    idx = np.empty(n, dtype=np.int64)
    m = 0
    for i in range(n):
        if alive[i]:
            idx[m] = i
            m += 1
    if m < need:
        return 0
    W = (m + 63) // 64
    nb = np.zeros((m, W), dtype=np.uint64)
    for a in range(m):
        ia = idx[a]
        for b in range(m):
            if adj[ia, idx[b]]:
                nb[a, b >> 6] |= np.uint64(1) << np.uint64(b & 63)
    # 2-adic structure: the R-1 odd elements have exactly one pair of maximal
    # 2-adic proximity ("top pair"), and v_2(top difference) >= R-2 (Lemma 9).
    # Enumerate the top pair (u,v), then a clique of size R-3 among common
    # neighbours w with v_2(w-u) < v_2(u-v), with (*) checked at every node.
    rest = need - 2
    cand = np.zeros((rest + 1, W), dtype=np.uint64)
    chosen = np.empty(need, dtype=np.int64)
    D = np.zeros(R, dtype=np.int64)
    minpow = np.int64(1) << (R - 2)
    for u in range(m):
        xu = dv[idx[u]]
        for v in range(u + 1, m):
            if not adj[idx[u], idx[v]]:
                continue
            xv = dv[idx[v]]
            dd = xu - xv
            if dd < 0:
                dd = -dd
            if dd % minpow != 0:
                continue
            low2 = dd & (-dd)
            cnt = 0
            for w in range(W):
                cand[0, w] = nb[u, w] & nb[v, w]
            for c in range(m):
                if (cand[0, c >> 6] >> np.uint64(c & 63)) & np.uint64(1):
                    e = dv[idx[c]] - xu
                    if e % low2 == 0:
                        cand[0, c >> 6] ^= np.uint64(1) << np.uint64(c & 63)
                    else:
                        cnt += 1
            if cnt < rest:
                continue
            D[0] = 0
            D[1] = xu
            D[2] = xv
            if rest == 0:
                if star_ok(D, R, primes, exps, npr):
                    for t in range(R):
                        out[t] = D[t]
                    return 1
                continue
            depth = 0
            while depth >= 0:
                c = -1
                for w in range(W):
                    x = cand[depth, w]
                    if x:
                        low = x & (~x + np.uint64(1))
                        bb = 0
                        y = low
                        while y > np.uint64(1):
                            y >>= np.uint64(1)
                            bb += 1
                        c = w * 64 + bb
                        cand[depth, w] = x ^ low
                        break
                if c < 0:
                    depth -= 1
                    continue
                D[depth + 3] = dv[idx[c]]
                if not star_ok(D, depth + 4, primes, exps, npr):
                    continue
                if depth == rest - 1:
                    for t in range(R):
                        out[t] = D[t]
                    return 1
                cnt = 0
                for w in range(W):
                    x = cand[depth, w] & nb[c, w]
                    cand[depth + 1, w] = x
                    cnt += popcnt(x)
                if cnt >= rest - depth - 1:
                    depth += 1
    return 0


@njit(parallel=True, cache=True)
def scan(R, bp, be, nb_, spf, k_lo, k_hi, res, outs):
    bval = 1
    for t in range(nb_):
        for _ in range(be[t]):
            bval *= bp[t]
    for k in prange(k_lo, k_hi):
        primes = np.zeros(MAXP, dtype=np.int64)
        exps = np.zeros(MAXP, dtype=np.int64)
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
    spf = np.arange(n + 1, dtype=np.int64)
    for p in range(2, int(n ** 0.5) + 1):
        if spf[p] == p:
            sl = spf[p * p::p]
            sl[sl == np.arange(p * p, n + 1, p)] = p
    return spf


def main():
    R = int(sys.argv[1]); k_lo = int(sys.argv[2]); k_hi = int(sys.argv[3])
    th = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
    set_num_threads(th)
    bf = bfac(R)
    bp = np.array(sorted(bf), dtype=np.int64)
    be = np.array([bf[p] for p in sorted(bf)], dtype=np.int64)
    b = 1
    for p, e in bf.items():
        b *= p ** e
    print("R", R, "b(R)", b, bf, "k range", k_lo, k_hi, flush=True)
    spf = make_spf(k_hi + 1)
    t0 = time.time()
    lo = k_lo
    while lo < k_hi:
        hi = min(lo + chunk, k_hi)
        res = np.zeros(hi - lo, dtype=np.int64)
        outs = np.zeros((hi - lo, R), dtype=np.int64)
        scan(R, bp, be, len(bp), spf, lo, hi, res, outs)
        bad = np.nonzero(res < 0)[0]
        hits = np.nonzero(res == 1)[0]
        for h in bad:
            print("OVERFLOW k", lo + h, flush=True)
        for h in hits:
            print("HIT k", lo + h, "tau", b * (lo + int(h)), "D", list(map(int, outs[h])), flush=True)
        print("done", lo, hi, "hits", len(hits), "t=%.1f" % (time.time() - t0), flush=True)
        lo = hi


if __name__ == "__main__":
    main()
