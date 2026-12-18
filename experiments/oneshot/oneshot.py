"""One-shot QUBOs for unconstrained edge-surplus community search from query q.

free_bqm(G, q)          : min -f(S), x_q = 1, no connectivity (take q's component afterwards).
connected_bqm(G, q, P)  : exact layer encoding of connectivity.
  x_v            v in S
  l_{v,k}        v in S at layer k  (k in L[v] = lengths of induced q-v paths; q is layer 0)
  s_{v,k,i}      slack bits
  P * (x_v - sum_k l_{v,k})^2                               (layer iff in S, at most one layer)
  P * (sum_{u in N(v)} l_{u,k-1} - l_{v,k} - sum_i 2^i s_{v,k,i})^2      for k >= 2
       (=> a node at layer k has a neighbour at layer k-1; k = 1 needs no term, since
        k = 1 is only allowed for neighbours of q)
  Zero penalty <=> S connected: BFS distances in G[S] are lengths of shortest paths in G[S],
  which are induced paths in G, so every connected S has a zero-penalty layering.
  Any violation costs >= P, so P > max_{S∋q} f(S) - OPT keeps the ground state = OPT.
"""
import math

import dimod


def induced_path_lengths(G, q):
    L = {v: set() for v in G}
    L[q].add(0)

    def dfs(path, pset, banned):
        u = path[-1]
        for w in G[u]:
            if w in pset or banned.get(w, 0) > 0:
                continue
            L[w].add(len(path))
            for x in G[u]:
                banned[x] = banned.get(x, 0) + 1
            path.append(w); pset.add(w)
            dfs(path, pset, banned)
            path.pop(); pset.discard(w)
            for x in G[u]:
                banned[x] -= 1

    dfs([q], {q}, {})
    return L


def objective_terms(G, q, alpha, bqm):
    """add -f(S) = -e[S] + alpha*C(|S|,2) over x variables, x_q = 1."""
    others = [v for v in G if v != q]
    for v in others:
        bqm.add_variable(("x", v), alpha)                 # alpha * x_q x_v
    for i, u in enumerate(others):
        for v in others[i + 1:]:
            bqm.add_interaction(("x", u), ("x", v), alpha)
    for u, v in G.edges():
        if q in (u, v):
            w = v if u == q else u
            bqm.add_variable(("x", w), -1.0)
        else:
            bqm.add_interaction(("x", u), ("x", v), -1.0)
    bqm.offset -= 0.0


def free_bqm(G, q, alpha=1 / 3):
    bqm = dimod.BinaryQuadraticModel("BINARY")
    objective_terms(G, q, alpha, bqm)
    return bqm


def _add_square(bqm, terms, const, P):
    """P * (const + sum c_i z_i)^2 for binary z_i."""
    bqm.offset += P * const * const
    for i, (zi, ci) in enumerate(terms):
        bqm.add_variable(zi, P * (ci * ci + 2 * const * ci))
        for zj, cj in terms[i + 1:]:
            bqm.add_interaction(zi, zj, 2 * P * ci * cj)


def connected_bqm(G, q, P, alpha=1 / 3, L=None):
    L = L or induced_path_lengths(G, q)
    bqm = dimod.BinaryQuadraticModel("BINARY")
    objective_terms(G, q, alpha, bqm)
    for v in G:
        if v == q:
            continue
        _add_square(bqm, [(("x", v), 1.0)] + [(("l", v, k), -1.0) for k in sorted(L[v])], 0.0, P)
    n_slack = 0
    for v in G:
        if v == q:
            continue
        for k in sorted(L[v]):
            if k < 2:
                continue
            nb = [u for u in G[v] if u != q and (k - 1) in L[u]]
            c = len(nb)
            b = max(1, math.ceil(math.log2(c + 1)))
            terms = [(("l", u, k - 1), 1.0) for u in nb] + [(("l", v, k), -1.0)]
            terms += [(("s", v, k, i), -float(2 ** i)) for i in range(b)]
            n_slack += b
            _add_square(bqm, terms, 0.0, P)
    return bqm, L, n_slack


def decode(sample, q):
    return {q} | {k[1] for k, val in sample.items() if k[0] == "x" and val}
