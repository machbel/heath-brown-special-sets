# Verifies the sets for R = 10 and R = 11 of the Computations section from the definition.
import math
def tau(D): 
    t = 1
    for i in range(len(D)):
        for j in range(i + 1, len(D)): t = math.lcm(t, abs(D[i] - D[j]))
    return t
def special(m):
    return all(m[j] - m[i] == math.gcd(m[i], m[j]) for i in range(len(m)) for j in range(i + 1, len(m)))
for D, N in [([0,5355,6048,13440,13770,17136,17280,18060,22680,38080], 717086060853120),
             ([0,2730,2880,3276,4480,4680,4992,5355,5760,7280,18720], 427087999326923545403520)]:
    print(len(D), tau(D), special([N + d for d in D]))
