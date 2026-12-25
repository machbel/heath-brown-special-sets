# Exact checks (Python big integers), independent of the numba code.
#  verify(D): tau(D), CRT translate N, and m_j - m_i = gcd(m_i, m_j) for all pairs of N + D.
#  star_gcd(D) and star_val(D): the gcd form of (*) and the valuation form; they must agree.
#  hubs(D): points o with mu_o 7-smooth, and mu_o.
import math, sys, random


def tau_of(D):
    t = 1
    for i, a in enumerate(D):
        for b in D[i + 1:]:
            t = math.lcm(t, abs(a - b))
    return t


def translate(D):
    N, M = 0, 1
    for i, a in enumerate(D):
        for b in D[i + 1:]:
            g = abs(b - a); r = (-a) % g
            gg = math.gcd(M, g)
            if (r - N) % gg:
                return None
            l = M // gg * g
            t = ((r - N) // gg * pow(M // gg, -1, g // gg)) % (g // gg) if g // gg > 1 else 0
            N = (N + M * t) % l; M = l
    return N, M


def special(m):
    return all(x > 0 for x in m) and all(y - x == math.gcd(x, y) for i, x in enumerate(m) for y in m[i + 1:])


def verify(D):
    D = sorted(D); assert len(set(D)) == len(D)
    t = tau_of(D); res = translate(D)
    assert res is not None, "no special translate"
    N, M = res; assert M == t
    if N + D[0] <= 0:
        N += t * ((-(N + D[0])) // t + 1)
    m = [N + d for d in D]
    assert special(m), "not special"
    return t, N


def star_gcd(D):
    n = len(D)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(n):
                for d in range(c + 1, n):
                    if len({a, b, c, d}) < 4:
                        continue
                    g = math.gcd(D[a] - D[b], D[c] - D[d])
                    if (D[a] - D[c]) % g:
                        return False
    return True


def primes_of(n):
    f = set(); p = 2
    while p * p <= n:
        while n % p == 0:
            f.add(p); n //= p
        p += 1
    if n > 1:
        f.add(n)
    return f


def star_val(D):
    # for every prime power p^l: at most one residue class mod p^l with >= 2 elements
    ps = set()
    for i, a in enumerate(D):
        for b in D[i + 1:]:
            ps |= primes_of(abs(a - b))
    for p in ps:
        q = p
        while True:
            cls = {}
            for x in D:
                cls.setdefault(x % q, []).append(x)
            big = sum(1 for v in cls.values() if len(v) >= 2)
            if big > 1:
                return False
            if big == 0:
                break
            q *= p
    return True


def mu(D, o):
    m = 1
    for x in D:
        if x != o:
            m = math.lcm(m, abs(x - o))
    return m


def smooth7(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def hubs(D):
    return [(o, mu(D, o)) for o in D if smooth7(mu(D, o))]


if __name__ == "__main__":
    # self-test of the gcd form of (*) against the valuation form on random sets
    random.seed(1)
    agree = 0
    for _ in range(20000):
        n = random.randint(4, 7)
        D = sorted(random.sample(range(0, 200), n))
        assert star_gcd(D) == star_val(D), D
        agree += 1
    print("gcd form == valuation form on", agree, "random sets")
    minimal = {
        3: [2, 3, 4], 4: [12, 15, 16, 18], 5: [72, 78, 80, 81, 84],
        6: [3600, 3660, 3672, 3675, 3680, 3690],
        7: [32760, 33488, 33540, 33579, 33600, 33670, 33696],
        8: [0, 552, 1242, 1288, 1449, 1512, 1656, 1932],
        9: [0, 330, 528, 880, 924, 1155, 1232, 1320, 1680],
        10: [0, 1160, 4872, 6264, 7560, 7830, 9135, 10440, 15660, 24360]}
    for R, D in minimal.items():
        t, N = verify(D)
        print(R, "tau", t, "7-smooth hubs (point, mu):", hubs(D))
    for line in sys.stdin if not sys.stdin.isatty() else []:
        pass
