"""Penalty weights for the exact layer encoding (connected_bqm) on Les Miserables, and a check
that the encoding is exact.

  small : 30 random G(n, 0.35) graphs (n = 7..9): the MILP ground state of connected_bqm with
          P = Fmax - OPT + 1 equals OPT and is connected.
  lm    : for every Les Miserables query, Fmax (best f without connectivity, MILP), P = Fmax - OPT + 1,
          and a check that the OPT community has zero penalty; writes penalty_lm.json here.

Usage: python experiments/oneshot/compute_penalty.py small|lm
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "opt"))
import numpy as np, networkx as nx
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from oneshot import free_bqm, connected_bqm, decode
from opt_cs import brute_force
from cs_qa.samplers import solve_bqm_milp
from cs_qa.datasets import les_miserables
A = 1 / 3

def fmax(G, q, alpha=A):
    """max e[S] - alpha C(|S|,2), q in S, no connectivity (tangent formulation)."""
    V = list(G); vi = {v: i for i, v in enumerate(V)}; E = list(G.edges()); n, m = len(V), len(E)
    nv = n + m + 1; c = np.zeros(nv); c[n:n + m] = -1; c[-1] = 1
    rows = 2 * m + n + 1; M = lil_matrix((rows, nv)); lo = np.full(rows, -np.inf); hi = np.zeros(rows); r = 0
    for t, (u, v) in enumerate(E):
        M[r, n + t], M[r, vi[u]] = 1, -1; r += 1
        M[r, n + t], M[r, vi[v]] = 1, -1; r += 1
    for j in range(0, n + 1):
        M[r, -1] = 1; M[r, :n] = -alpha * j; lo[r] = alpha * (j * (j - 1) / 2 - j * j); hi[r] = np.inf; r += 1
    lb = np.zeros(nv); lb[vi[q]] = 1; ub = np.r_[np.ones(n + m), np.inf]
    res = milp(c, integrality=np.r_[np.ones(n), np.zeros(m + 1)], bounds=Bounds(lb, ub),
               constraints=LinearConstraint(M.tocsr(), lo, hi))
    return -res.fun

def layered_sample(G, q, S, L, bqm):
    H = G.subgraph(S); d = nx.single_source_shortest_path_length(H, q)
    s = {v: 0 for v in bqm.variables}
    for v in S:
        if v == q: continue
        s[("x", v)] = 1; s[("l", v, d[v])] = 1
    for v in G:
        if v == q: continue
        for k in L[v]:
            if k < 2: continue
            nb = [u for u in G[v] if u != q and (k - 1) in L[u]]
            val = sum(s[("l", u, k - 1)] for u in nb) - s[("l", v, k)]
            i = 0
            while ("s", v, k, i) in s:
                s[("s", v, k, i)] = (val >> i) & 1; i += 1
    return s

mode = sys.argv[1]
if mode == "small":
    rng = random.Random(0); bad = 0; cnt = 0
    for t in range(30):
        n = rng.randint(7, 9)
        G = nx.gnp_random_graph(n, 0.35, seed=rng.randint(0, 10**6))
        if not nx.is_connected(G): continue
        q = rng.randrange(n); _, opt = brute_force(G, q)
        P = fmax(G, q) - opt + 1
        bqm, L, _ = connected_bqm(G, q, P)
        s = solve_bqm_milp(bqm); S = decode(s, q)
        ok = abs(-bqm.energy(s) - opt) < 1e-6 and nx.is_connected(G.subgraph(S))
        cnt += 1; bad += not ok
        print(f"n={n} q={q} vars={bqm.num_variables} OPT={opt:.3f} P={P:.3f} ground=-{bqm.energy(s):.3f} ok={ok}", flush=True)
    print("small graphs:", cnt, "bad:", bad)
else:
    G = les_miserables()
    opt = {r["query"]: (r["opt"], r["community"]) for r in map(json.loads, open(ROOT / "data" / "opt_small.jsonl")) if r["graph"] == "les_miserables"}
    out = open(HERE / "penalty_lm.json", "w"); res = {}
    for q in G:
        Fm = fmax(G, q); o, comm = opt[q]; P = Fm - o + 1
        bqm, L, ns = connected_bqm(G, q, P)
        s = layered_sample(G, q, comm, L, bqm)
        e = bqm.energy(s)
        res[q] = {"Fmax": Fm, "opt": o, "P": P, "vars": bqm.num_variables, "slack": ns, "zero_pen_ok": bool(abs(-e - o) < 1e-6)}
        print(q, res[q], flush=True)
    json.dump(res, out); print("all zero-penalty ok:", all(r["zero_pen_ok"] for r in res.values()))
