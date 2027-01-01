# Heath-Brown's special sets: a quadratic lower bound, a τ–diameter trade-off, and computations

Preprint, with its search code and logs. The paper is [`paper/special.pdf`](paper/special.pdf) and its source is [`paper/special.tex`](paper/special.tex).

A finite set {m₁ < … < m_R} of positive integers is **special** if m_j − m_i = gcd(m_i, m_j) for all i < j. Heath-Brown introduced these sets, and they drive the best known upper bounds towards Erdős problem #368. Let τ be the least common multiple of the differences and Δ the diameter of the set.

## Results

**Proved in the paper:**
- log m_R ≥ (log 2/π²)·R² − log 2;
- log τ ≥ (2 − O(R^(−1/3)))·(log 2/π²)·R²;
- the trade-off log τ ≫ min(R³, R⁴/log Δ);
- log Δ ≥ (1/3 − o(1))·R log R;
- explicit versions of Heath-Brown's constructions;
- a relaxed model which shows that order R² is the limit of these lower-bound methods.

**Computed (exhaustive searches; the evidence is computational, not a proof):**

a(R) is the least τ over special sets with R elements (OEIS [A221279](https://oeis.org/A221279)).

| R | a(R) | status |
|---|---|---|
| 2–4 | 1, 2, 12 | agrees with OEIS |
| 5 | **72** | OEIS currently lists 120 |
| 6 | **3600** | OEIS currently lists 5040 |
| 7 | 131040 | agrees with OEIS |
| 8 | **18083520** | new |
| 9 | **5182531200** | new |
| 10 | **1548043078982400** | new; rests on a single program (a full scan, k ≤ 426599173) |
| 11 | a(10) < a(11) ≤ **11279718672892750080000** | upper bound from an explicit set |

The R = 11 upper bound comes from E = {0, 8064, 14400, 16380, 22320, 22400, 23400, 24960, 26775, 28800, 93600}, whose translate 9757538429497832937600 + E is special. It is the set of least τ found by a hub search (see the paper); whether it is optimal is open.

## Reproducing

Everything is in [`anc/`](anc/); see [`anc/README.txt`](anc/README.txt). It needs Python 3 with numpy and numba.

```
cd anc
python check_sets.py                       # checks the R = 10 and R = 11 sets from the definition
python check_coverage.py a10_k*.log        # checks that the R = 10 scan covers 1 <= k <= 426599173
python a_search.py 9 1 42846 8 200000      # recomputes a(9) = 120960*42845 (k_hi exclusive; ~30 s)
```

### The R = 10 scan

a(10) = 3628800 · 426599173 comes from scanning every k with 1 ≤ k ≤ 426599173 (τ = 3628800 k) with program 1. The scan was run in six blocks, one log each; the fourth argument is the number of threads (any value; it does not change the result) and the last is the chunk size:

```
python a_search.py 10 1 2200001 8 200000           # a10_k1_2200000.log
python a_search.py 10 2200001 40000001 8 200000    # a10_k2200001_40000000.log
python a_search.py 10 40000001 197000001 8 200000  # a10_k40000001_197000000.log
python a_search.py 10 197000001 200000001 8 200000 # a10_k197000001_200000000.log
python a_search.py 10 200000001 260000001 8 200000 # a10_k200000001_260000000.log
python a_search.py 10 260000001 426599174 8 200000 # a10_k260000001_426599173.log
```

k_hi is exclusive. The only HIT is at k = 426599173. The logged runs took about 127 hours of wall time in total. Some were launched with a larger k_hi and stopped once their block was covered, as their first lines show; `check_coverage.py` confirms that the logged chunks cover the whole range with no gaps. To check the HIT alone, run `python a_search.py 10 426599173 426599174 1 1`. Program 3, written independently, was run only for k ≤ 400000 as a partial cross-check: `python a_search3.py 10 1 400001 8 20000` (a10_program3_k1_400000.log).

## Provenance

The arguments and computations were developed with extensive assistance from AI models, and automated adversarial referee passes checked the proofs and the numerical claims. The author has checked the proofs and all numerical claims. No independent human mathematician has refereed the paper yet.

## License

The code is under the MIT license ([`LICENSE`](LICENSE)). The paper is © 2026 Víctor Gómez, distributed under CC BY 4.0.
