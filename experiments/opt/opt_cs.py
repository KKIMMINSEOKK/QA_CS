"""Exact connected edge-surplus community search containing q (MILP).

max  sum_{e in E} y_e - z
s.t. x_q = 1, y_uv <= x_u, y_uv <= x_v,
     single-commodity flow from q: for v != q, inflow(v) - outflow(v) = x_v,
     g_{u->v} <= (n-1) x_u, g_{u->v} <= (n-1) x_v           (=> G[S] connected)
     z >= alpha * (C(j,2) + j (k - j)) for j = 0..n, k = sum x
                                                            (tangents of alpha*C(k,2), exact at integer k)
"""
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def opt_edge_surplus(G, q, alpha=1 / 3, time_limit=None):
    """Returns (S, f(S)) for an optimal S, or (None, None) if the time limit is hit."""
    V = list(G.nodes())
    vi = {v: i for i, v in enumerate(V)}
    E = list(G.edges())
    n, m = len(V), len(E)
    arcs = E + [(v, u) for u, v in E]
    ox, oy, og, oz = 0, n, n + m, n + m + 2 * m
    nv = oz + 1
    c = np.zeros(nv)
    c[oy:oy + m] = -1
    c[oz] = 1
    lb, ub = np.zeros(nv), np.r_[np.ones(n + m), np.full(2 * m, np.inf), np.inf]
    lb[vi[q]] = 1
    js = range(n + 1)
    rows = 2 * m + (n - 1) + 4 * m + len(js)
    A = lil_matrix((rows, nv))
    lo, hi = np.full(rows, -np.inf), np.zeros(rows)
    r = 0
    for t, (u, v) in enumerate(E):                       # y <= x_u, y <= x_v
        A[r, oy + t], A[r, vi[u]] = 1, -1; r += 1
        A[r, oy + t], A[r, vi[v]] = 1, -1; r += 1
    for v in V:                                          # flow balance
        if v == q:
            continue
        for a, (s, t_) in enumerate(arcs):
            if t_ == v:
                A[r, og + a] += 1
            if s == v:
                A[r, og + a] -= 1
        A[r, vi[v]] = -1
        lo[r] = hi[r] = 0
        r += 1
    for a, (s, t_) in enumerate(arcs):                   # capacity
        A[r, og + a], A[r, vi[s]] = 1, -(n - 1); r += 1
        A[r, og + a], A[r, vi[t_]] = 1, -(n - 1); r += 1
    for j in js:                                         # z >= alpha*(C(j,2) + j(k-j))
        A[r, oz] = 1
        A[r, ox:ox + n] = -alpha * j
        lo[r], hi[r] = alpha * (j * (j - 1) / 2 - j * j), np.inf
        r += 1
    integ = np.r_[np.ones(n), np.zeros(m + 2 * m + 1)]
    res = milp(c, integrality=integ, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A.tocsr(), lo, hi),
               options={"time_limit": time_limit} if time_limit else None)
    if res.status == 1:                                  # time limit: not proven optimal
        return None, None
    if not res.success:
        raise RuntimeError(res.message)
    S = [V[i] for i in range(n) if res.x[i] > 0.5]
    k = len(S)
    val = G.subgraph(S).number_of_edges() - alpha * k * (k - 1) / 2
    assert nx.is_connected(G.subgraph(S)) and q in S
    return S, val


def brute_force(G, q, alpha=1 / 3):
    """Enumerate every connected set containing q (tiny graphs only)."""
    best, bestS = float("-inf"), None
    seen = set()
    frontier = [frozenset([q])]
    while frontier:
        nxt = []
        for S in frontier:
            k = len(S)
            val = G.subgraph(S).number_of_edges() - alpha * k * (k - 1) / 2
            if val > best:
                best, bestS = val, S
            for u in {w for v in S for w in G[v]} - S:
                T = S | {u}
                if T not in seen:
                    seen.add(T)
                    nxt.append(T)
        frontier = nxt
    return bestS, best
