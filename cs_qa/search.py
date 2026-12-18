"""Query-centred community search by local expansion and leaf removal.

    S <- {q}
    repeat:
        expansion: one QUBO over the 1-hop candidates N1 and the 2-hop look-ahead nodes N2;
                   the best read with X1 ≠ ∅ and f(S ∪ X1 ∪ X2) > f(S) is taken, only X1 is added
                   (no such read -> stop)
        removal:   one QUBO over the leaves (except q) of a spanning tree of S, at most
                   |X1| - 1 deletions; the best read is applied if it increases f
                   (>= with --removal-accept-equal)
    answer: the best visited S.

Connectivity holds by construction (additions are neighbours of S, deletions are tree leaves),
so the QUBOs carry no penalty terms.

Switches (defaults = the main method):
    tree_rebuild=True      rebuild the tree before every removal (False: incremental tree)
    removal_precheck=True  skip the removal QUBO when its coefficients prove no deletion helps
    expand_prune=None      prune look-ahead nodes; None = on for edge surplus without
                           expand_look_removal / joint, off otherwise
    removal_accept_equal=False  accept removals that keep f unchanged
Appendix variants:
    expand_look_removal    (A, "E") expansion QUBO also anticipates deleting current leaves
    removal_look_expand    (A, "R") removal QUBO also anticipates additions within
                           removal_look_hops of S; only the deletions are applied
    joint                  (B-3) one QUBO per round with deletion variables; X1 is added first,
                           then the read's deletions are applied greedily if they keep S
                           connected; no separate removal round. joint_del_all: deletion
                           variables for every S node except q instead of the tree leaves.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import networkx as nx

from .objectives import EdgeSurplus, Objective
from .samplers import StepSampler
from .steps import (assign_parents, joint_bqm, lookahead_expansion, pick_max, rebuild_tree,
                    removal_bqm, removal_certified_empty)


@dataclass
class StepRecord:
    size_before: int
    frontier_size: int
    n_added: int
    score_after: float
    n_distinct_reads: int
    n_nonempty_reads: int
    lowest_energy_read_empty: bool
    added: list = field(default_factory=list)   # nodes added in this step
    # per-step details: deleted, joint_deleted, lookahead (expansion QUBO info), removal_skipped
    # (named "refine" for compatibility with earlier result files)
    refine: Optional[dict] = None


@dataclass
class RunResult:
    community: list
    score: float
    stop_reason: str                 # stalled | exhausted | max_expansions
    steps: List[StepRecord] = field(default_factory=list)
    trajectory_sizes: List[int] = field(default_factory=list)
    events: list = field(default_factory=list)          # one entry per removal round
    timing: Optional[dict] = None                        # wall / sampler / classical / tree seconds

    def to_dict(self):
        return asdict(self)


def run_once(G: nx.Graph, q, objective: Objective, sampler: StepSampler,
             rng: random.Random, max_expansions: int = 50,
             tree_rebuild: bool = True, removal_precheck: bool = True,
             expand_prune: Optional[bool] = None, removal_accept_equal: bool = False,
             expand_look_removal: bool = False, removal_look_expand: bool = False,
             removal_look_hops: int = 1, joint: bool = False,
             joint_del_all: bool = False) -> RunResult:
    """One run of the search (see the module docstring). Ties are broken with rng."""
    if q not in G:
        raise ValueError(f"query {q!r} not in graph")
    if joint and not tree_rebuild:
        raise ValueError("joint needs tree_rebuild")
    if joint_del_all and not joint:
        raise ValueError("joint_del_all needs joint")
    if expand_prune is None:
        expand_prune = isinstance(objective, EdgeSurplus) and not (expand_look_removal or joint)
    if expand_prune and not isinstance(objective, EdgeSurplus):
        raise ValueError("expand_prune needs the edge-surplus objective")

    t_wall, s0, t_tree = time.perf_counter(), sampler.sample_time_s, 0.0
    order = {v: i for i, v in enumerate(G.nodes())}
    S = [q]
    parent = {q: None}
    children = {q: set()}
    history = [(list(S), objective.score(S))]
    steps: List[StepRecord] = []
    events: list = []
    stop_reason = None
    n_exp = 0

    while True:
        if n_exp >= max_expansions:
            stop_reason = "max_expansions"
            break
        inS = set(S)
        frontier = sorted({u for v in S for u in G[v]} - inS, key=order.__getitem__)
        if not frontier:
            stop_reason = "exhausted"
            break

        # ---- expansion ----------------------------------------------------------
        look_del = ([v for v in S if v != q and (joint_del_all or not children.get(v))]
                    if (expand_look_removal or joint) else None)
        X, s, n_reads, n_nonempty, lowest_empty, look_info = lookahead_expansion(
            G, S, frontier, objective, sampler, order, rng, q=q, look_del=look_del,
            joint=joint and bool(look_del), prune=expand_prune)
        Yj = list(look_info["D"]) if joint and look_info.get("D") else []
        if X is None:
            stop_reason = "stalled"
            steps.append(StepRecord(len(S), len(frontier), 0, history[-1][1], n_reads, 0,
                                    lowest_empty))
            break
        n_exp += 1
        X.sort(key=order.__getitem__)
        S_prev = list(S)
        _t0 = time.perf_counter()
        if Yj:                                   # joint: tree is rebuilt below
            Yjs = set(Yj)
            S = [v for v in S if v not in Yjs]
        elif not tree_rebuild:
            assign_parents(G, inS, X, q, parent, children, order, rng)
        S = S + X
        if tree_rebuild:
            rebuild_tree(G, S, q, parent, children, order)
        t_tree += time.perf_counter() - _t0
        history.append((list(S), s))
        step = StepRecord(len(S_prev), len(frontier), len(X), s,
                          n_reads, n_nonempty, lowest_empty, list(X))

        # ---- removal ------------------------------------------------------------
        leaves = [] if joint else [v for v in S if v != q and not children.get(v)]
        Y: list = []
        f_before, size_before = s, len(S)
        max_del = len(X) - 1                     # every round grows S by >= 1
        removal_skipped = False
        look_adds: list = []
        if leaves and max_del >= 1:
            if removal_look_expand:
                Sset = set(S)
                layer = {u for v in S for u in G[v]} - Sset
                seen_la = Sset | layer
                la_set = set(layer)
                for _ in range(removal_look_hops - 1):
                    layer = {w for u in layer for w in G[u]} - seen_la
                    seen_la |= layer; la_set |= layer
                look_adds = sorted(la_set, key=order.__getitem__)
                rbqm = joint_bqm(objective, S, leaves, look_adds)
            else:
                rbqm = removal_bqm(objective, S, leaves)
            if (removal_precheck and not removal_look_expand
                    and removal_certified_empty(rbqm, max_del)):
                removal_skipped = True
        if leaves and max_del >= 1 and not removal_skipped:
            rs = sampler.sample(rbqm).aggregate()
            best_f = float("-inf")
            rcands = []
            for sample in rs.samples():
                cand = [v for v in leaves if sample[v] == 1]
                if not cand or len(cand) > max_del:
                    continue
                cs = set(cand)
                la = [u for u in look_adds if sample[u] == 1]
                rcands.append((cand, objective.score([v for v in S if v not in cs] + la)))
            if rcands:
                Y, best_f = pick_max(rcands, lambda c: c[1], rng)
            if Y:
                blocked = (best_f < f_before - 1e-9) if removal_accept_equal \
                    else (best_f <= f_before + 1e-9)
                if blocked:
                    Y = []
        if Y:
            Ys = set(Y)
            S = [v for v in S if v not in Ys]
            for v in Y:
                children[parent[v]].discard(v)
                del parent[v], children[v]
            f_after = objective.score(S)
            history.append((list(S), f_after))
        else:
            f_after = f_before
        Xs = set(X)
        events.append({"step": n_exp, "n_candidates": len(leaves), "n_look_adds": len(look_adds),
                       "deleted": len(Y), "deleted_old": sum(1 for v in Y if v not in Xs),
                       "f_before": f_before, "size_before": size_before,
                       "f_after": f_after, "size_after": len(S)})
        step.refine = {"deleted": list(Y), "joint_deleted": list(Yj), "lookahead": look_info,
                       "removal_skipped": removal_skipped}
        steps.append(step)

    c, sc = max(history, key=lambda t: t[1])
    res = RunResult(c, sc, stop_reason, steps, [len(c) for c, _ in history], events)
    wall, samp = time.perf_counter() - t_wall, sampler.sample_time_s - s0
    res.timing = {"wall": wall, "sampler": samp, "classical": wall - samp, "tree": t_tree}
    return res


def search(G: nx.Graph, q, objective: Objective, sampler: StepSampler, n_runs: int = 20,
           **kwargs) -> dict:
    """n_runs independent runs (run_once keyword arguments pass through); keep the best."""
    rng = random.Random(None if sampler.seed is None else sampler.seed + sampler.n_calls)
    runs = [run_once(G, q, objective, sampler, rng, **kwargs) for _ in range(n_runs)]
    best = max(runs, key=lambda r: r.score)
    return {
        "query": q,
        "community": best.community,
        "score": best.score,
        "size": len(best.community),
        "n_runs": n_runs,
        "n_runs_hit_best": sum(1 for r in runs if abs(r.score - best.score) < 1e-12),
        "runs": [r.to_dict() for r in runs],
    }


__all__ = ["search", "run_once", "RunResult", "StepRecord"]
