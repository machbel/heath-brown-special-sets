# Big-tau variant of hub.py: lcms are stored as u = lcm/b(R) (exact, int64), and the bound
# is lowered adaptively after each hit (ADAPT), so it finds the minimum below Tmax.
# Hub search: all sets D (|D| = R, condition (*), tau(D) <= Tmax) that contain a point o
# ("hub") whose mu_o = lcm_{x in D} |x - o| has all its prime factors in a given set P0.
#
# Translate so that o = 0.  Every other x in D satisfies |x| = |x - o| | mu_o, so x is
# +-(a P0-smooth number v with lcm(v, b(R)) <= Tmax).  We enumerate (R-1)-subsets X of
# these signed numbers with
#   * tau({0} u X) <= Tmax, where tau is always taken together with b(R) (b(R) | tau(D)
#     for every D with (*) and |D| = R, Lemma lem:vp); exact running lcm, so this prune
#     is sound (tau of a subset divides tau of the set);
#   * condition (*) checked by the gcd form: for disjoint pairs {a,b},{c,d}:
#     gcd(a-b, c-d) | (a-c)  (equivalent to (*), see REPORT.md, Lemma G).
# No assumption on the size of the other prime factors of tau.
#
# usage: python hub.py R Tmax [threads] [extra_primes_comma_separated or -] [Xmax]
# With Xmax: only hub distances |x| <= Xmax (i.e. sets whose points are within Xmax of the hub).
import sys, math, time
import numpy as np
from numba import njit, prange, set_num_threads, int64


def bR(R):
    b = 1
    for p in range(2, R):
        if all(p % q for q in range(2, int(p ** 0.5) + 1)):
            e = (R - 2) // (p - 1)
            b *= p ** e
    return b


def smooth_vertices(primes, Tmax, b):
    """all v = prod p^a (p in primes) with lcm(v, b) <= Tmax"""
    out = []

    def rec(i, v):
        if i == len(primes):
            if math.lcm(v, b) <= Tmax:
                out.append(v)
            return
        p = primes[i]
        x = v
        while math.lcm(x, b) <= Tmax:
            rec(i + 1, x)
            x *= p
    rec(0, 1)
    return sorted(out)


@njit(cache=True, inline='always')
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(cache=True, inline='always')
def lcm_cap(a, b, cap):
    # lcm(a,b) for positive a,b, or -1 if it exceeds cap
    g = gcd(a, b)
    a1 = a // g
    if a1 > cap // b:
        return -1
    return a1 * b


@njit(cache=True)
def ulcm_d(u, d, b, cap):
    # u' such that b*u' = lcm(b*u, d) (d > 0, d < 2^31), or -1 if u' > cap
    dd = d
    r = ((b % dd) * (u % dd)) % dd
    g = gcd(r, dd) if r != 0 else dd
    m = dd // g
    if m > 1 and u > cap // m:
        return -1
    return u * m


@njit(cache=True)
def star_add(P, k, y):
    # P[0:k] satisfies (*); does P[0:k] u {y} ?  gcd form on disjoint pairs (y,p),(c,d)
    for i in range(k):
        dyp = y - P[i]
        if dyp < 0:
            dyp = -dyp
        for c in range(k):
            if c == i:
                continue
            for d in range(c + 1, k):
                if d == i:
                    continue
                dcd = P[c] - P[d]
                if dcd < 0:
                    dcd = -dcd
                g = gcd(dyp, dcd)
                if g > 1:
                    dyc = y - P[c]
                    if dyc % g != 0:
                        return False
    return True



@njit(cache=True)
def star_pair(P, k, y, z):
    # P[0:k] u {y} and P[0:k] u {z} satisfy (*); check pairs-of-pairs involving both y and z
    dyz = y - z
    if dyz < 0:
        dyz = -dyz
    for c in range(k):
        for d in range(c + 1, k):
            dcd = P[c] - P[d]
            if dcd < 0:
                dcd = -dcd
            g = gcd(dyz, dcd)
            if g > 1:
                if (y - P[c]) % g != 0:
                    return False
    for c in range(k):
        dyc = y - P[c]
        if dyc < 0:
            dyc = -dyc
        for d in range(k):
            if d == c:
                continue
            dzd = z - P[d]
            if dzd < 0:
                dzd = -dzd
            g = gcd(dyc, dzd)
            if g > 1:
                if (y - z) % g != 0:
                    return False
    return True


MCORE = 1500
ADAPT = True


@njit(cache=True)
def core_prune(P, k, cidx, clcm, lev, m, r, V, Tmax, alive, deg, adj, bb):
    # candidates (level lev, m entries) must contain an r-clique of pairwise compatible
    # points; compatible(z,w): lcm(clcm_z, clcm_w, |z-w|) <= Tmax and (*) for P[0:k] u {z,w}.
    # Remove candidates of degree < r-1 repeatedly (sound: a vertex of an r-clique has
    # r-1 compatible neighbours inside the candidate set).
    for a in range(m):
        alive[a] = 1
        deg[a] = 0
    for a in range(m):
        za = V[cidx[lev, a]]
        for c in range(a + 1, m):
            zc = V[cidx[lev, c]]
            ok = 1
            L = lcm_cap(clcm[lev, a], clcm[lev, c], Tmax[0])
            if L < 0:
                ok = 0
            else:
                d = za - zc
                if d < 0:
                    d = -d
                if ulcm_d(L, d, bb, Tmax[0]) < 0:
                    ok = 0
                elif not star_pair(P, k, za, zc):
                    ok = 0
            adj[a, c] = ok
            adj[c, a] = ok
            if ok:
                deg[a] += 1
                deg[c] += 1
    changed = True
    while changed:
        changed = False
        for a in range(m):
            if alive[a] and deg[a] < r - 1:
                alive[a] = 0
                changed = True
                for c in range(m):
                    if alive[c] and adj[a, c]:
                        deg[c] -= 1
    w = 0
    for a in range(m):
        if alive[a]:
            cidx[lev, w] = cidx[lev, a]
            clcm[lev, w] = clcm[lev, a]
            w += 1
    return w

@njit(cache=True)
def search_from(i1, V, b, Tmax, R, sols, nsol_max, cnt):
    n = V.shape[0]
    need = R - 1           # points besides the hub
    P = np.zeros(R, dtype=np.int64)
    ccnt = np.zeros(need + 1, dtype=np.int64)
    cpos = np.zeros(need + 1, dtype=np.int64)
    taus = np.zeros(need + 1, dtype=np.int64)
    x1 = V[i1]
    P[0] = 0
    P[1] = x1
    ax1 = x1 if x1 > 0 else -x1
    t1 = ulcm_d(1, ax1, b, Tmax[0])
    if t1 < 0:
        return 0
    taus[1] = t1
    tmpi = np.empty(n - i1, dtype=np.int64)
    tmpl = np.empty(n - i1, dtype=np.int64)
    m = 0
    for j in range(i1 + 1, n):
        y = V[j]
        ay = y if y > 0 else -y
        L = ulcm_d(t1, ay, b, Tmax[0])
        if L < 0:
            continue
        d = y - x1
        if d < 0:
            d = -d
        L = ulcm_d(L, d, b, Tmax[0])
        if L < 0:
            continue
        tmpi[m] = j
        tmpl[m] = L
        m += 1
    if m < need - 1:
        return 0
    cidx = np.empty((need + 1, m), dtype=np.int64)
    clcm = np.empty((need + 1, m), dtype=np.int64)
    for r in range(m):
        cidx[1, r] = tmpi[r]
        clcm[1, r] = tmpl[r]
    ccnt[1] = m
    cpos[1] = 0
    alive = np.empty(MCORE, dtype=np.uint8)
    deg = np.empty(MCORE, dtype=np.int64)
    adj = np.empty((MCORE, MCORE), dtype=np.uint8)
    if need - 1 >= 2 and m <= MCORE:
        m = core_prune(P, 2, cidx, clcm, 1, m, need - 1, V, Tmax, alive, deg, adj, b)
        ccnt[1] = m
        if m < need - 1:
            return 0
    depth = 1             # number of non-hub points chosen
    nfound = 0
    nodes = 0
    while depth >= 1:
        if depth == need:
            # record
            if nfound < nsol_max:
                for t in range(R):
                    sols[nfound, t] = P[t]
                sols[nfound, R] = taus[depth]
            nfound += 1
            if ADAPT and taus[depth] - 1 < Tmax[0]:
                Tmax[0] = taus[depth] - 1
            depth -= 1
            continue
        if ccnt[depth] - cpos[depth] < need - depth:
            depth -= 1
            continue
        q = cpos[depth]
        cpos[depth] = q + 1
        j = cidx[depth, q]
        y = V[j]
        tnew = clcm[depth, q]
        if not star_add(P, depth + 1, y):
            continue
        nodes += 1
        cnt[depth + 1] += 1
        P[depth + 1] = y
        taus[depth + 1] = tnew
        if depth + 1 == need:
            depth += 1
            continue
        # filter remaining candidates
        m = 0
        for r in range(q + 1, ccnt[depth]):
            jj = cidx[depth, r]
            z = V[jj]
            L = lcm_cap(clcm[depth, r], tnew, Tmax[0])
            if L < 0:
                continue
            d = z - y
            if d < 0:
                d = -d
            L = ulcm_d(L, d, b, Tmax[0])
            if L < 0:
                continue
            if not star_pair(P, depth + 1, y, z):
                continue
            cidx[depth + 1, m] = jj
            clcm[depth + 1, m] = L
            m += 1
        r = need - (depth + 1)
        if r >= 2 and m >= r and m <= MCORE:
            m = core_prune(P, depth + 2, cidx, clcm, depth + 1, m, r, V, Tmax, alive, deg, adj, b)
        if m < r:
            continue
        ccnt[depth + 1] = m
        cpos[depth + 1] = 0
        depth += 1
    cnt[0] = nodes
    return nfound


@njit(parallel=True, cache=True)
def run_all(V, b, Tmax, R, order, res, solbuf, nodecnt):
    nsol_max = solbuf.shape[1]
    for t in prange(order.shape[0]):
        i1 = order[t]
        cnt = np.zeros(R + 1, dtype=np.int64)
        sols = np.zeros((nsol_max, R + 1), dtype=np.int64)
        nf = search_from(i1, V, b, Tmax, R, sols, nsol_max, cnt)
        res[t] = nf
        for u in range(R + 1):
            nodecnt[t, u] = cnt[u]
        k = nf if nf < nsol_max else nsol_max
        for s in range(k):
            for u in range(R + 1):
                solbuf[t, s, u] = sols[s, u]


def main():
    R = int(sys.argv[1]); Tmax = int(float(sys.argv[2])) if "e" in sys.argv[2] else int(sys.argv[2])
    th = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    extra = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] not in ('', '-') else []
    Xmax = int(float(sys.argv[5])) if len(sys.argv) > 5 else None
    set_num_threads(th)
    b = bR(R)
    primes = [2, 3, 5, 7] + extra
    pos = smooth_vertices(primes, Tmax, b)
    if Xmax is not None:
        pos = [v for v in pos if v <= Xmax]
    # order: decreasing |v|; within equal |v| positive first.  Symmetry x -> -x: we keep
    # only branches whose first (largest |x|) point is positive, after which every set is
    # still found (its mirror image has the same tau and the same hub).
    V = np.array(sorted([v for v in pos] + [-v for v in pos], key=lambda v: (-abs(v), -v)), dtype=np.int64)
    UB = np.array([Tmax // b], dtype=np.int64)
    print("R", R, "Tmax", Tmax, "b", b, "primes", primes, "Xmax", Xmax, "vertices", len(V), flush=True)
    t0 = time.time()
    n = len(V)
    order = np.array([i for i in range(n) if V[i] > 0], dtype=np.int64)
    import os
    if os.environ.get('REVERSE'):
        order = order[::-1].copy()
    no = len(order)
    res = np.zeros(no, dtype=np.int64)
    nodes = np.zeros((no, R + 1), dtype=np.int64)
    solbuf = np.zeros((no, 8, R + 1), dtype=np.int64)
    # small first-vertex index = large |x1| (fast); process in chunks with progress lines
    chunk = max(th * 4, 16)
    # START=k resumes a stopped run: first vertices order[k:] only (earlier ones already done)
    start = int(os.environ.get('START', 0))
    if start:
        print('resume from', start, flush=True)
    for lo in range(start, no, chunk):
        hi = min(no, lo + chunk)
        r_ = np.zeros(hi - lo, dtype=np.int64)
        n_ = np.zeros((hi - lo, R + 1), dtype=np.int64)
        s_ = np.zeros((hi - lo, 8, R + 1), dtype=np.int64)
        run_all(V, b, UB, R, order[lo:hi], r_, s_, n_)
        res[lo:hi] = r_; nodes[lo:hi] = n_; solbuf[lo:hi] = s_
        for t in range(hi - lo):
            for q in range(min(r_[t], 8)):
                print("HIT tau", b * int(s_[t, q, R]), "D", sorted(int(x) for x in s_[t, q, :R]), flush=True)
        print("progress %d/%d first |x| down to %d  t=%.1f nodes=%d bound=%d" % (hi, no, abs(int(V[order[hi - 1]])), time.time() - t0, int(nodes[:hi, 0].sum()), b * int(UB[0])), flush=True)
    found = set()
    for t in range(start, no):
        for s in range(min(res[t], 8)):
            D = sorted(int(x) for x in solbuf[t, s, :R])
            D = tuple(x - D[0] for x in D)
            E = tuple(sorted(D[-1] - x for x in D))
            found.add((b * int(solbuf[t, s, R]), min(D, E)))
    print("time %.1f s, nodes %d, raw hits %d, distinct sets %d" % (time.time() - t0, nodes[:, 0].sum(), res.sum(), len(found)), flush=True)
    print("nodes per depth", list(map(int, nodes[:, 2:].sum(axis=0))), flush=True)
    for tau, D in sorted(found):
        print("SET tau", tau, "D", list(D), flush=True)


if __name__ == "__main__":
    main()
