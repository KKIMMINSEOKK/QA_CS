"""Building blocks of one search round: growth tree, expansion QUBO (with look-ahead and
pruning), removal QUBO (with the skip test), and the QUBOs of the appendix variants.

Notation: S is the current community (a list, q first), N1 = N(S) \\ S the 1-hop candidates,
N2 the nodes at distance 2 from S (look-ahead only, never added).
"""

from __future__ import annotations

import heapq
import time

from .objectives import Objective

EPS = 1e-12
TIE_EPS = 1e-9


def pick_max(items, key, rng=None):
    """argmax of key over items; ties (within TIE_EPS) -> first item, or a uniformly
    random one when rng is given."""
    vals = [key(x) for x in items]
    top = max(vals)
    if rng is None:
        return items[vals.index(top)]
    return rng.choice([x for x, v in zip(items, vals) if v >= top - TIE_EPS])


# --------------------------------------------------------------------------- #
# growth tree (deletable nodes = leaves except q)
# --------------------------------------------------------------------------- #
def assign_parents(G, S_before: set, X: list, q, parent: dict, children: dict, order: dict,
                   rng=None):
    """Incremental tree (--no-tree-rebuild): every new node x gets a parent in S_before,
    preferring 0) q or a node that already had children, 1) a node chosen as parent earlier in
    this batch, 2) any other node. rng=None: nodes in node order, ties by node order;
    rng given: random processing order and random tie-break."""
    had_children = {v for v in S_before if children.get(v)}
    chosen_now: set = set()
    xs = sorted(X, key=order.__getitem__)
    if rng is not None:
        rng.shuffle(xs)
    for x in xs:
        cands = [p for p in G[x] if p in S_before]

        def prio(p):
            if p == q or p in had_children:
                return 0
            if p in chosen_now:
                return 1
            return 2
        if rng is None:
            p = min(cands, key=lambda p: (prio(p), order[p]))
        else:
            best = min(prio(p) for p in cands)
            p = rng.choice(sorted((p for p in cands if prio(p) == best), key=order.__getitem__))
        parent[x] = p
        children.setdefault(p, set()).add(x)
        children.setdefault(x, set())
        chosen_now.add(p)


def rebuild_tree(G, S: list, q, parent: dict, children: dict, order: dict):
    """Removal-aware tree (default): a spanning tree of G[S] rooted at q, rebuilt from scratch.
    Nodes are attached best-first by d_S(v) = |N(v) ∩ S| (ties: node order), each to its
    in-tree neighbour with the largest d_S, so weakly attached nodes end up as leaves unless
    every path from q to some node runs through them. G[S] must be connected.
    O(vol(S) + e[S] log |S|)."""
    inS = set(S)
    d = {v: sum(1 for u in G[v] if u in inS) for v in S}
    parent.clear(); children.clear()
    parent[q] = None; children[q] = set()
    heap = [(-d[u], order[u], u) for u in G[q] if u in inS]
    heapq.heapify(heap)
    while heap:
        _, _, v = heapq.heappop(heap)
        if v in parent:
            continue
        p = max((u for u in G[v] if u in parent), key=lambda u: (d[u], -order[u]))
        parent[v] = p
        children[p].add(v)
        children[v] = set()
        for u in G[v]:
            if u in inS and u not in parent:
                heapq.heappush(heap, (-d[u], order[u], u))
    assert len(parent) == len(inS), "G[S] not connected"


# --------------------------------------------------------------------------- #
# QUBOs
# --------------------------------------------------------------------------- #
def removal_bqm(objective: Objective, S: list, leaves: list):
    """Energy over y (1 = delete) equal to -f(S \\ Y)."""
    A = [v for v in S if v not in set(leaves)]
    bqm = objective.step_bqm(A, leaves)          # over keep-variables x = 1 - y
    for v in leaves:
        bqm.flip_variable(v)
    return bqm


def joint_bqm(objective: Objective, S: list, leaves: list, adds: list):
    """Energy over y_v (v in leaves, 1 = delete) and x_u (u in adds, 1 = add),
    equal to -f((S \\ Y) ∪ X)."""
    Ls = set(leaves)
    A = [v for v in S if v not in Ls]
    bqm = objective.step_bqm(A, list(leaves) + list(adds))   # keep/add variables
    for v in leaves:
        bqm.flip_variable(v)                                    # keep -> delete
    return bqm


def removal_certified_empty(bqm, max_del=None, eps: float = 1e-9) -> bool:
    """Removal skip test (--removal-precheck): True if every nonempty deletion set Y with
    |Y| <= max_del (None = any size) has energy > E(0) + eps, i.e. f(S \\ Y) < f(S) - eps
    (BINARY bqm over y, 1 = delete). Sufficient test from the coefficients only: for every v,
    h_v + 1/2 * (sum of the max_del - 1 most negative J_uv, or of all negative J_uv if max_del
    is None) > eps, since E(y) - E(0) >= sum_{v in Y} (h_v + 1/2 * sum_{u in Y \\ v} min(0, J_uv))."""
    neg = {v: [] for v in bqm.variables}
    for (u, v), J in bqm.quadratic.items():
        if J < 0:
            neg[u].append(J)
            neg[v].append(J)
    for v in bqm.variables:
        js = sorted(neg[v])
        if max_del is not None:
            js = js[:max(max_del - 1, 0)]
        if bqm.linear[v] + 0.5 * sum(js) <= eps:
            return False
    return True


# --------------------------------------------------------------------------- #
# expansion
# --------------------------------------------------------------------------- #
def prune_lookahead(G, n_S: int, N1s: set, N2: list, alpha: float):
    """Optimum-preserving pruning of the look-ahead nodes N2 (--expand-prune, edge surplus).
    A node v in N2 has d_S(v) = 0, so for any X ⊆ B \\ {v} (B = N1 ∪ N2) its marginal gain is
    d_X(v) - α(|S| + |X|) <= (1-α) d_B(v) - α|S|. If that bound is < 0, v is in no maximiser of
    f(S ∪ Y ∪ Z) over Z ⊆ N2, for every fixed Y ⊆ N1, so dropping it keeps the best look-ahead
    value of every 1-hop choice. Peeling: after a drop the bound is re-checked on the remaining
    B (k-core-like queue). N1 is never pruned. Returns the kept N2 (same order)."""
    B2 = set(N2)
    thr = alpha * n_S
    dB = {v: sum(1 for u in G[v] if u in N1s or u in B2) for v in N2}
    queue = [v for v in N2 if (1 - alpha) * dB[v] - thr < -1e-9]
    removed = set(queue)
    while queue:
        v = queue.pop()
        for u in G[v]:
            if u in B2 and u not in removed:
                dB[u] -= 1
                if (1 - alpha) * dB[u] - thr < -1e-9:
                    removed.add(u)
                    queue.append(u)
    return [v for v in N2 if v not in removed]


def greedy_connected_deletions(G, T: list, q, D: list, cap, order: dict) -> list:
    """Appendix B-3 (--joint): from the read's deletions D, delete greedily from T = S ∪ X1 in
    order of largest removal gain (smallest current d_T, ties: node order), each only if T minus
    the deleted nodes stays connected (q included); stop after cap deletions (None = no cap).
    A node skipped once is retried after later deletions."""
    cur = set(T)
    deg = {v: sum(1 for u in G[v] if u in cur) for v in D}
    rest, out = set(D), []
    while rest and (cap is None or len(out) < cap):
        done = False
        for v in sorted(rest, key=lambda v: (deg[v], order[v])):
            cur.discard(v)
            seen, todo = {q}, [q]
            while todo:
                x = todo.pop()
                for u in G[x]:
                    if u in cur and u not in seen:
                        seen.add(u); todo.append(u)
            if len(seen) == len(cur):
                out.append(v); rest.discard(v)
                for u in G[v]:
                    if u in deg:
                        deg[u] -= 1
                done = True
                break
            cur.add(v)
        if not done:
            break
    return out


def lookahead_expansion(G, S, N1, objective, sampler, order, rng=None, q=None,
                        look_del=None, joint: bool = False, prune: bool = False):
    """One expansion QUBO over N1 and the 2-hop nodes N2 (energy = -f(S ∪ X1 ∪ X2)).
    A read qualifies if X1 = read ∩ N1 is nonempty and its look-ahead value f(S ∪ X1 ∪ X2)
    exceeds f(S); the qualifying read with the largest look-ahead value is taken and only X1
    is added.

    prune: drop N2 nodes with prune_lookahead before building the QUBO.
    look_del (appendix A "E", --expand-look-removal): deletion variables y_v for the current
      removable leaves join the QUBO (energy = -f((S \\ D) ∪ X1 ∪ X2)) and reads are judged by
      that value; a read whose D exceeds the removal cap |X1| - 1 is judged with D = ∅.
      Only X1 is added.
    joint (appendix B-3, --joint, with look_del): X1 is added first, then the read's deletions
      are applied greedily (greedy_connected_deletions, at most |X1| - 1); value
      f(((S ∪ X1) \\ D) ∪ X2); info["D"] = D of the chosen read.

    Returns (X1, f of the state after the move, n_reads, n_nonempty, lowest_empty, info);
    X1 is None when no read qualifies (stall)."""
    inS = set(S)
    N1 = list(N1)
    N1s = set(N1)
    N2 = sorted({w for u in N1s for w in G[u]} - inS - N1s, key=order.__getitem__)
    n2_raw, t_prune = len(N2), 0.0
    if prune and N2:
        _t0 = time.perf_counter()
        N2 = prune_lookahead(G, len(S), N1s, N2, objective.alpha)
        t_prune = time.perf_counter() - _t0
    look_del = list(look_del or [])
    _t0 = time.perf_counter()
    sbqm = (joint_bqm(objective, S, look_del, N1 + N2) if look_del
            else objective.step_bqm(S, N1 + N2))
    t_bqm = time.perf_counter() - _t0
    agg = sampler.sample(sbqm).aggregate()
    cands, n_nonempty = [], 0
    for sample in agg.samples():
        X1 = [v for v in N1 if sample[v] == 1]
        if not X1:
            continue
        n_nonempty += 1
        X2 = [v for v in N2 if sample[v] == 1]
        if joint:
            Dr = [v for v in look_del if sample[v] == 1]
            cap = len(X1) - 1
            D = greedy_connected_deletions(G, S + X1, q, Dr, cap, order) if Dr and cap != 0 else []
            Ds = set(D)
            cands.append((X1, X2, objective.score([v for v in S if v not in Ds] + X1 + X2), D))
        elif look_del:
            D = [v for v in look_del if sample[v] == 1]
            if len(D) > len(X1) - 1:
                D = []
            Ds = set(D)
            cands.append((X1, X2, objective.score([v for v in S if v not in Ds] + X1 + X2), D))
        else:
            cands.append((X1, X2, objective.score(S + X1 + X2)))
    lowest = agg.first.sample
    lowest_empty = not any(lowest[v] == 1 for v in N1)
    info = {"n1": len(N1), "n2": len(N2), "n_del": len(look_del), "t_bqm": t_bqm}
    if prune:
        info.update(n2_raw=n2_raw, n2_pruned=n2_raw - len(N2), t_prune=t_prune)
    f0 = objective.score(S)
    cands = [c for c in cands if c[2] > f0 + EPS]
    info["n_qualified"] = len(cands)
    if not cands:
        return None, None, len(agg), 0, lowest_empty, info
    best = pick_max(cands, lambda c: c[2], rng)
    X1, X2, flook = best[:3]
    if look_del:
        info["d_look"] = len(best[3])
    if joint:
        Ds = set(best[3])
        info["D"] = list(best[3])
        return (list(X1), objective.score([v for v in S if v not in Ds] + X1), len(agg),
                n_nonempty, lowest_empty, info)
    info.update(x2=len(X2), f_look=flook)
    return list(X1), objective.score(S + X1), len(agg), n_nonempty, lowest_empty, info
