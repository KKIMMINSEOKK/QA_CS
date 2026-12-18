"""Baselines from Tsourakakis et al., KDD'13: LocalSearchOQC (Algorithm 2) and GreedyOQC
(Algorithm 1), adapted to connected community search with a single query node.

LocalSearchOQC:

Original algorithm (constrained variant, Sec. 4.2: start from Q, never remove Q):

    S <- {q};  t <- 1
    while b1 and t <= T_max:
        while there is u not in S with f(S ∪ {u}) >= f(S):  S <- S ∪ {u}
        if there is u in S \\ {q} with f(S \\ {u}) >= f(S):  S <- S \\ {u}
        else: b1 <- False
        t <- t + 1

"There is u" is implemented as first-improvement over a random order, as in the
paper's description. Modifications:

* connectivity -- additions are restricted to the frontier N(S) \\ S, and a node
  may be removed only if it is not an articulation point of G[S].
* answer       -- the best set visited along the trajectory.

Edge-surplus gains are kept in O(1) via d_S(u) = |N(u) ∩ S|:
    add u    : d_S(u) - alpha * |S|
    remove u : alpha * (|S| - 1) - d_S(u)
"""

from __future__ import annotations

import random
from typing import Optional

import networkx as nx


def _local_search(G: nx.Graph, q, g_add, g_rem, f0, t_max: int, rng: random.Random) -> dict:
    """LocalSearchOQC with connectivity (see the module docstring) for any objective whose
    add/remove gains depend only on d_S(u), |S| and vol(S): g_add(u, d_S(u), |S|, vol) and
    g_rem(u, d_S(u), |S|, vol), with f({q}) = f0. Returns the raw best value."""
    k = dict(G.degree())
    S = {q}
    vol = k[q]
    dS = {u: 1 for u in G[q]}         # d_S(u) for every u with d_S(u) > 0
    frontier = set(G[q])
    f = f0
    best, best_f = None, float("-inf")
    sizes = [1]
    n_adds = n_removes = n_ap_checks = 0

    def record():
        nonlocal best, best_f
        if f > best_f:
            best, best_f = list(S), f

    def add(u):
        nonlocal f, vol
        f += g_add(u, dS.get(u, 0), len(S), vol)
        vol += k[u]
        S.add(u)
        frontier.discard(u)
        for x in G[u]:
            dS[x] = dS.get(x, 0) + 1
            if x not in S:
                frontier.add(x)
        sizes.append(len(S))
        record()

    def remove(u):
        nonlocal f, vol
        f += g_rem(u, dS.get(u, 0), len(S), vol)
        vol -= k[u]
        S.remove(u)
        for x in G[u]:
            dS[x] -= 1
            if dS[x] == 0:
                del dS[x]
                frontier.discard(x)
        if dS.get(u, 0) > 0:
            frontier.add(u)
        sizes.append(len(S))
        record()

    record()
    t, b1 = 1, True
    while b1 and t <= t_max:
        # ---- addition phase: first improvement, random order ------------------
        while True:
            cand = list(frontier)
            rng.shuffle(cand)
            u = next((v for v in cand if g_add(v, dS[v], len(S), vol) >= 0), None)
            if u is None:
                break
            add(u)
            n_adds += 1
        # ---- removal phase: first improvement, random order, no articulation --
        cand = [v for v in S if v != q]
        rng.shuffle(cand)
        aps = None                         # computed lazily, at most once per phase
        removed = False
        for v in cand:
            if g_rem(v, dS.get(v, 0), len(S), vol) < 0:
                continue
            if dS.get(v, 0) > 1:           # degree-1 nodes in G[S] are never cut vertices
                if aps is None:
                    aps = set(nx.articulation_points(G.subgraph(S)))
                    n_ap_checks += 1
                if v in aps:
                    continue
            remove(v)
            n_removes += 1
            removed = True
            break
        if not removed:
            b1 = False
        t += 1

    return {"community": best, "score": best_f, "stop_reason": "local_opt" if not b1 else "t_max",
            "iterations": t - 1, "n_adds": n_adds, "n_removes": n_removes,
            "n_articulation_checks": n_ap_checks, "trajectory_sizes": sizes}


def local_search_oqc(G: nx.Graph, q, alpha: float = 1.0 / 3.0, t_max: int = 50,
                     rng: Optional[random.Random] = None) -> dict:
    """LocalSearchOQC on edge surplus; gains add u: d_S(u) - alpha|S|,
    remove u: alpha(|S| - 1) - d_S(u)."""
    return _local_search(G, q,
                         lambda u, d, n, vol: d - alpha * n,
                         lambda u, d, n, vol: alpha * (n - 1) - d,
                         0.0, t_max, rng or random.Random())


def local_search_oqc_modularity(G: nx.Graph, q, t_max: int = 50,
                                rng: Optional[random.Random] = None) -> dict:
    """LocalSearchOQC on single-community modularity Q(S) = e[S]/m - (vol(S)/2m)^2. Gains are
    kept exactly as integers F = 4m·e[S] - vol(S)^2 = 4m^2·Q:
        add u    : 4m·d_S(u) - 2·vol·k_u - k_u^2
        remove u : 2·vol·k_u - k_u^2 - 4m·d_S(u)"""
    m = G.number_of_edges()
    M4 = 4 * m
    k = dict(G.degree())
    r = _local_search(G, q,
                      lambda u, d, n, vol: M4 * d - 2 * vol * k[u] - k[u] * k[u],
                      lambda u, d, n, vol: 2 * vol * k[u] - k[u] * k[u] - M4 * d,
                      -k[q] * k[q], t_max, rng or random.Random())
    r["score"] = r["score"] / (M4 * m)
    return r


def search_lsoqc(G: nx.Graph, q, alpha: float = 1.0 / 3.0, t_max: int = 50,
                 n_runs: int = 20, seed: Optional[int] = None,
                 objective: str = "edge_surplus") -> dict:
    """n_runs independent randomized runs; keep the best community.
    objective="modularity" runs the same local search on single-community modularity."""
    rng = random.Random(seed)
    if objective == "modularity":
        runs = [local_search_oqc_modularity(G, q, t_max, rng) for _ in range(n_runs)]
    elif objective == "edge_surplus":
        runs = [local_search_oqc(G, q, alpha, t_max, rng) for _ in range(n_runs)]
    else:
        raise ValueError(f"LSOQC does not support objective {objective!r}")
    best = max(runs, key=lambda r: r["score"])
    return {
        "query": q,
        "community": best["community"],
        "score": best["score"],
        "size": len(best["community"]),
        "n_runs": n_runs,
        "n_runs_hit_best": sum(1 for r in runs if abs(r["score"] - best["score"]) < 1e-9),
        "runs": runs,
    }


def greedy_oqc(G: nx.Graph, q, alpha: float = 1.0 / 3.0, connected: bool = True) -> dict:
    """GreedyOQC (Tsourakakis et al., KDD'13, Algorithm 1) in its constrained form
    (Sec. 4.2: query vertices are never removed).

    Peel the whole graph: repeatedly remove the vertex of minimum degree in G[S_i]
    (ties: the earlier node in G's node order), never q, until S = {q}.

    connected=False -- the paper as written: return argmax f(S_i) over the peeling
        sequence; S_i may be disconnected.
    connected=True  -- community-search adaptation (as in Sozio & Gionis, KDD'10):
        after every removal, drop the components that do not contain q. Removals
        outside q's component never change degrees inside it, so this visits exactly
        the q-components C_q(S_i) of the plain peeling sequence; they are scored
        with union-find while re-adding the vertices in reverse peeling order.
    Deterministic (one run)."""
    import heapq
    idx = {v: i for i, v in enumerate(G)}
    deg = dict(G.degree())
    alive = set(G)
    heap = [(deg[v], idx[v], v) for v in G if v != q]
    heapq.heapify(heap)
    order = []                                    # removal order
    e, k = G.number_of_edges(), G.number_of_nodes()
    best_f, best_i = e - alpha * k * (k - 1) / 2, 0   # best_i = number of removals done
    while heap:
        d, _, v = heapq.heappop(heap)
        if v not in alive or d != deg[v]:
            continue
        alive.remove(v)
        order.append(v)
        e -= deg[v]
        k -= 1
        for u in G[v]:
            if u in alive:
                deg[u] -= 1
                if u != q:
                    heapq.heappush(heap, (deg[u], idx[u], u))
        f = e - alpha * k * (k - 1) / 2
        if not connected and f > best_f:
            best_f, best_i = f, len(order)

    if not connected:
        S = set(G) - set(order[:best_i])
        return {"community": list(S), "score": best_f,
                "n_components": nx.number_connected_components(G.subgraph(S))}

    # connected: re-add in reverse peeling order, track q's component
    parent, size, edges = {q: q}, {q: 1}, {q: 0}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def score_q():
        r = find(q)
        s = size[r]
        return edges[r] - alpha * s * (s - 1) / 2, s

    best_f, _ = score_q()
    best_i = len(order)
    for j in range(len(order) - 1, -1, -1):       # S = V minus order[:j]
        v = order[j]
        parent[v], size[v], edges[v] = v, 1, 0
        for u in G[v]:
            if u in parent:
                ru, rv = find(u), find(v)
                if ru == rv:
                    edges[ru] += 1
                else:
                    if size[ru] < size[rv]:
                        ru, rv = rv, ru
                    parent[rv] = ru
                    size[ru] += size[rv]
                    edges[ru] += edges[rv] + 1
        f, s = score_q()
        if f > best_f:
            best_f, best_i = f, j
    S = set(G) - set(order[:best_i])
    C = nx.node_connected_component(G.subgraph(S), q)
    return {"community": list(C), "score": best_f, "n_components": 1}


def search_greedy_oqc(G: nx.Graph, q, alpha: float = 1.0 / 3.0, connected: bool = True) -> dict:
    r = greedy_oqc(G, q, alpha, connected=connected)
    return {"query": q, "community": r["community"], "score": r["score"],
            "size": len(r["community"]), "n_runs": 1, "n_runs_hit_best": 1, "runs": [r]}
