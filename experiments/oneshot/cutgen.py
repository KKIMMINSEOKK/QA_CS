"""Lazy cut generation for unconstrained edge-surplus community search (one-shot QUBO + cuts).

Round t: sample  -f(S) + P * sum_cuts (sum_{u in N(C)} x_u - x_v - sum_i 2^i s_i)^2   (x_q = 1)
  - lowest-energy read connected -> stop.
  - else for every component C of G[S] without q: add cut  x_v <= sum_{u in N(C)} x_u,
    v = max-degree node of C. Valid for every connected S containing q (any q-v path leaves C
    through N(C)), violated by the current read (N(C) ∩ S = ∅). |N(C)| = 1: P * x_v (1 - x_u), no slack.
Answer: best f over all connected reads of all rounds.
Stops also when the QUBO would exceed max_vars or after max_rounds.
"""
import math
import sys
from pathlib import Path

import dimod
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oneshot import _add_square, decode, free_bqm

ALPHA = 1 / 3


def f_of(G, S):
    k = len(S)
    return G.subgraph(S).number_of_edges() - ALPHA * k * (k - 1) / 2


def add_cut(bqm, v, boundary, P, cid):
    if len(boundary) == 1:
        (u,) = boundary
        bqm.add_variable(("x", v), P)
        bqm.add_interaction(("x", v), ("x", u), -P)
        return 0
    b = math.ceil(math.log2(len(boundary) + 1))
    terms = [(("x", u), 1.0) for u in boundary] + [(("x", v), -1.0)]
    terms += [(("c", cid, i), -float(2 ** i)) for i in range(b)]
    _add_square(bqm, terms, 0.0, P)
    return b


def cut_generation(G, q, P, sample_fn, max_rounds=30, max_vars=175):
    """sample_fn(bqm) -> dimod.SampleSet. Returns dict with rounds and the answer."""
    bqm = free_bqm(G, q)
    cuts, rounds = [], []
    best_f, best_S = None, None
    stop = "max_rounds"
    for t in range(max_rounds):
        ss = sample_fn(bqm)
        n_conn = 0
        for d in ss.data(["sample", "energy"]):
            S = decode(d.sample, q)
            if nx.is_connected(G.subgraph(S)):
                n_conn += 1
                f = f_of(G, S)
                if best_f is None or f > best_f:
                    best_f, best_S = f, sorted(S)
        low = decode(ss.first.sample, q)
        H = G.subgraph(low)
        comps = [C for C in nx.connected_components(H) if q not in C]
        rounds.append({"vars": bqm.num_variables, "lowest_connected": not comps,
                       "n_components_cut": len(comps), "n_connected_reads": n_conn,
                       "lowest_f": f_of(G, low)})
        if not comps:
            stop = "connected"
            break
        new = bqm.copy()
        for C in comps:
            v = max(C, key=G.degree)
            boundary = sorted({u for w in C for u in G[w]} - set(C))
            add_cut(new, v, boundary, P, len(cuts))
            cuts.append((v, boundary))
        if new.num_variables > max_vars:
            stop = "too_large"
            break
        bqm = new
    coefs = [abs(b) for b in list(bqm.linear.values()) + list(bqm.quadratic.values()) if abs(b) > 1e-12]
    return {"query": q, "stop": stop, "n_rounds": len(rounds), "n_cuts": len(cuts),
            "final_vars": bqm.num_variables, "coef_max": max(coefs), "coef_min": min(coefs), "best_f": best_f, "best_S": best_S, "rounds": rounds}
