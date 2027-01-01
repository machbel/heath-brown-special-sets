Ancillary files: computations of a(R) = min tau over special sets with R elements.

a_search.py     program 1 (the element alone in its class mod 2 at 0, signed odd divisors).
                Used for the full scan R = 10:  python a_search.py 10 k_lo k_hi threads 200000
                (scans k_lo <= k < k_hi)
a_check2.py     program 2 (min D = 0, positive divisors, (*) by counting residue classes).
a_search3.py    program 3 (2-adically closest pair at {0,u}).
verify6.py      exact verification of a set D: CRT translate, definition, both forms of (*).
check_sets.py   checks the sets for R = 10 and R = 11 given in the paper.
hub_big.py      hub search (sets with a point o whose mu_o is smooth over given primes,
                all points within Xmax of o); finds the least tau below Tmax.
check_coverage.py  python check_coverage.py a10_k*.log
                checks that the blocks of the R = 10 scan cover 1 <= k <= 426599173.

Logs of the R = 10 scan with program 1 (tau = 3628800 k), split by range of k:
  a10_k1_2200000.log, a10_k2200001_40000000.log, a10_k40000001_197000000.log,
  a10_k197000001_200000000.log, a10_k200000001_260000000.log,
  a10_k260000001_426599173.log
The only HIT is at k = 426599173 (tau = 1548043078982400). The run for k in
[40000001, 197000001) was stopped once that range was covered; the range
[197000001, 200000001) was run separately.
Commands for these blocks (k_hi exclusive; the fourth argument, the number of
threads, does not change the result):
  python a_search.py 10 1 2200001 8 200000
  python a_search.py 10 2200001 40000001 8 200000
  python a_search.py 10 40000001 197000001 8 200000
  python a_search.py 10 197000001 200000001 8 200000
  python a_search.py 10 200000001 260000001 8 200000
  python a_search.py 10 260000001 426599174 8 200000
The HIT alone:  python a_search.py 10 426599173 426599174 1 1
a10_program3_k1_400000.log   program 3, R = 10, k <= 400000.
a9_scan.log, a9_check2.log   R = 9 with programs 1 and 2.

h11_p11_x8e4_T5847e20.log  R = 11 hub search with 11-smooth mu_o, Xmax = 8e4
                (python hub_big.py 11 5.847e23 12 11 8e4); its SET line is the set E
                of the paper (translated so that min E = 0).
h11_p11_x4e4_T178e22.log  the same with Xmax = 4e4 and Tmax = 1.78e24; least tau
                584662257575450518464000 in that class.
h11_p7_x6e4_T97e23.log  R = 11 hub search with 7-smooth mu_o, Xmax = 6e4; least tau
                1771534996138653729984000 in that class.
h11_p7_x15e4_T178e22.log  the same search with Xmax = 1.5e5 and Tmax = 1.78e24
                (python hub_big.py 11 1.78e24 12 - 1.5e5); finds the same least tau again.
h11_p11_x2e5_T1128e19.log  11-smooth mu_o, Xmax = 2e5, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 19 11 2e5); finds only E.
h11_p13_x8e4_T1128e19.log  13-smooth mu_o, Xmax = 8e4, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 12 11,13 8e4); finds only E.
h11_p13_x12e4_T1128e19.log, h11_p13_x12e4_T1128e19_r672.log
                13-smooth mu_o, Xmax = 1.2e5, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 12 11,13 1.2e5); the run was stopped
                after 672 first vertices and resumed with START=672 (second log).
                Together they find only E.
h11_p17_x8e4_T1128e19.log, h11_p17_x8e4_T1128e19_r228.log
                17-smooth mu_o, Xmax = 8e4, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 19 11,13,17 8e4); stopped after 228
                first vertices and resumed with START=228. Together they find only E.
h11_p13_x2e5_T1128e19.log  13-smooth mu_o, Xmax = 2e5, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 12 11,13 2e5); finds only E.
                This class contains the 11-smooth class within 2e5 and the
                13-smooth classes within 8e4 and 1.2e5 above.
h11_p17_x12e4_T1128e19.log  17-smooth mu_o, Xmax = 1.2e5, Tmax = 1.128e22
                (python hub_big.py 11 1.128e22 19 11,13,17 1.2e5); finds only E.
                This class contains the 17-smooth class within 8e4 above.
hub_big.py: the environment variable START=k skips the first k first vertices
                (in the order of the progress lines), to resume a stopped run.

Requirements: Python 3, numpy, numba.
