# Checks that the logs of the a(10) scan cover every k in [1, 426599173] without gaps,
# and lists every HIT and OVERFLOW line.
# usage: python check_coverage.py a10_k*.log
import sys, re
iv, hits, ovf = [], set(), 0
for fn in sys.argv[1:]:
    for l in open(fn, encoding='utf-8-sig'):
        l = l.strip()
        m = re.match(r'done (\d+) (\d+) hits (\d+)', l)
        if m: iv.append((int(m[1]), int(m[2]), int(m[3])))
        if l.startswith('HIT'): hits.add(l)
        if l.startswith('OVERFLOW'): ovf += 1
iv.sort()
cur, gaps = 1, []
for a, b, h in iv:            # a block "done a b" covers a <= k < b
    if a > cur: gaps.append((cur, a))
    cur = max(cur, b)
print('blocks', len(iv), 'covered k in [1, %d)' % cur, 'gaps', gaps)
print('HIT lines:', sorted(hits))
print('OVERFLOW lines:', ovf)
