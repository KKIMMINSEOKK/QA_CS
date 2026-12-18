"""Brute-force check of the optimum-preserving pruning of look-ahead (2-hop) nodes (--expand-prune).

On 400 random instances (|N1| <= 6, |N2| <= 9) it checks, for every subset Y of the 1-hop
candidates N1, that  max_Z f(S | Y | Z)  over Z subset of N2 equals the maximum over the kept
nodes only, and that no maximiser uses a pruned node.

Usage: python experiments/check_prune_bruteforce.py   (about 15 s)
"""
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx  # noqa: E402

from cs_qa.steps import prune_lookahead  # noqa: E402

a = 1/3
def f(G, T):
    T = set(T); return sum(1 for v in T for u in G[v] if u in T) / 2 - a * len(T) * (len(T) - 1) / 2
rng = random.Random(0); n_inst = n_pr = n_peel = 0
while n_inst < 400:
    n = rng.randint(8, 22); p = rng.uniform(0.1, 0.5)
    G = nx.gnp_random_graph(n, p, seed=rng.randint(0, 10**9))
    if not nx.is_connected(G): continue
    q = 0; S = {q}
    for _ in range(rng.randint(0, 8)):                       # random connected S
        fr = {u for v in S for u in G[v]} - S
        if not fr: break
        S.add(rng.choice(sorted(fr)))
    N1 = {u for v in S for u in G[v]} - S
    N2 = sorted({w for u in N1 for w in G[u]} - S - N1)
    if not N1 or not N2 or len(N1) > 6 or len(N2) > 9: continue
    n_inst += 1
    kept = prune_lookahead(G, len(S), N1, N2, a)
    if len(kept) < len(N2): n_pr += 1
    # peeling-only removals: nodes not removable in the first pass
    first = [v for v in N2 if (1-a)*sum(1 for u in G[v] if u in N1 or u in set(N2)) - a*len(S) < -1e-9]
    if len(N2) - len(kept) > len(first): n_peel += 1
    for r in range(len(N1) + 1):
        for Y in itertools.combinations(sorted(N1), r):
            best = lambda C: max(f(G, S | set(Y) | set(Z)) for k in range(len(C) + 1) for Z in itertools.combinations(C, k))
            b_full, b_kept = best(N2), best(kept)
            assert abs(b_full - b_kept) < 1e-9, (S, Y, b_full, b_kept)
            # every maximiser over full N2 avoids pruned nodes
            pr = set(N2) - set(kept)
            for k in range(len(N2) + 1):
                for Z in itertools.combinations(N2, k):
                    if abs(f(G, S | set(Y) | set(Z)) - b_full) < 1e-9: assert not (set(Z) & pr)
print(f"instances {n_inst}, with pruning {n_pr}, with peeling beyond first pass {n_peel}: all per-Y optima preserved, no maximiser uses a pruned node")
