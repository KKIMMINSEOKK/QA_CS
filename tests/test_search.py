import itertools
import random

import networkx as nx
import pytest

from cs_qa import CommunityModularity, EdgeSurplus, StepSampler, run_once, search
from cs_qa.datasets import karate, les_miserables

CONFIGS = {
    "main": {},
    "accept_equal": {"removal_accept_equal": True},
    "no_rebuild": {"tree_rebuild": False},
    "no_precheck": {"removal_precheck": False},
    "no_prune": {"expand_prune": False},
    "E": {"expand_look_removal": True},
    "R": {"removal_look_expand": True},
    "R2": {"removal_look_expand": True, "removal_look_hops": 2},
    "ER": {"expand_look_removal": True, "removal_look_expand": True},
    "B3": {"joint": True},
    "B3_del_all": {"joint": True, "joint_del_all": True},
}


def replay_and_check(G, q, obj, r, kw):
    """Replays a run: every state is connected and contains q, only 1-hop nodes are added,
    deletions respect the cap and the acceptance rule, and the answer is the best state."""
    S = [q]
    states = [(list(S), obj.score(S))]
    for step in r.steps:
        if not step.added:
            assert step is r.steps[-1] and r.stop_reason == "stalled"
            break
        info = step.refine
        look = info["lookahead"]
        Ss = set(S)
        N1 = {u for v in S for u in G[v]} - Ss
        N2 = {w for u in N1 for w in G[u]} - Ss - N1
        assert look["n1"] == len(N1)
        assert look["n2"] + look.get("n2_pruned", 0) == len(N2)
        assert set(step.added) <= N1
        Yj = set(info["joint_deleted"])
        assert q not in Yj and len(Yj) <= len(step.added) - 1
        S = [v for v in S if v not in Yj] + step.added
        assert nx.is_connected(G.subgraph(S))
        assert step.score_after == pytest.approx(obj.score(S))
        states.append((list(S), obj.score(S)))
        Y = set(info["deleted"])
        assert q not in Y and len(Y) <= max(len(step.added) - 1, 0)
        if info["removal_skipped"]:
            assert not Y
        if Y:
            f_before = obj.score(S)
            S = [v for v in S if v not in Y]
            assert nx.is_connected(G.subgraph(S))
            if not kw.get("removal_look_expand"):
                if kw.get("removal_accept_equal"):
                    assert obj.score(S) >= f_before - 1e-9
                else:
                    assert obj.score(S) > f_before + 1e-9
            states.append((list(S), obj.score(S)))
    assert r.score == pytest.approx(max(s for _, s in states))
    assert q in r.community and nx.is_connected(G.subgraph(r.community))
    assert r.score == pytest.approx(obj.score(r.community))


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_runs_valid_edge_surplus(name):
    kw = CONFIGS[name]
    for G, qs in ((karate(), [0, 5, 16, 25, 33]), (les_miserables(), ["Napoleon", "Valjean", "Fantine"])):
        obj = EdgeSurplus(G)
        sampler = StepSampler("sa", num_reads=30, seed=0)
        for q in qs:
            r = run_once(G, q, obj, sampler, random.Random(0), **kw)
            replay_and_check(G, q, obj, r, kw)
            pruned = any("n2_pruned" in s.refine["lookahead"] for s in r.steps if s.added)
            default_prune = not (kw.get("expand_look_removal") or kw.get("joint"))
            assert pruned == (kw.get("expand_prune", default_prune) and any(s.added for s in r.steps))


def test_runs_valid_modularity():
    G = karate()
    obj = CommunityModularity(G)
    sampler = StepSampler("sa", num_reads=30, seed=0)
    for q in [0, 16, 33]:
        r = run_once(G, q, obj, sampler, random.Random(0))
        replay_and_check(G, q, obj, r, {})
    with pytest.raises(ValueError):
        run_once(G, 0, obj, sampler, random.Random(0), expand_prune=True)


def test_invalid_combinations():
    G = karate()
    obj, sampler = EdgeSurplus(G), StepSampler("sa", num_reads=10, seed=0)
    with pytest.raises(ValueError):
        run_once(G, 0, obj, sampler, random.Random(0), joint=True, tree_rebuild=False)
    with pytest.raises(ValueError):
        run_once(G, 0, obj, sampler, random.Random(0), joint_del_all=True)


def test_exact_first_expansion_is_lookahead_optimum():
    """With an exact sampler the first expansion takes the best look-ahead read (pruning on)."""
    G = karate()
    obj = EdgeSurplus(G)
    q = 16
    N1 = sorted(G[q])
    N2 = sorted({w for u in N1 for w in G[u]} - {q} - set(N1))
    r = run_once(G, q, obj, StepSampler("exact"), random.Random(0), max_expansions=1)
    look = r.steps[0].refine["lookahead"]
    brute = max(obj.score([q] + list(X1) + list(X2))
                for k in range(1, len(N1) + 1) for X1 in itertools.combinations(N1, k)
                for j in range(len(N2) + 1) for X2 in itertools.combinations(N2, j))
    assert look["f_look"] == pytest.approx(brute)


def test_search_best_of_runs():
    G = karate()
    res = search(G, 0, EdgeSurplus(G), StepSampler("sa", num_reads=20, seed=0), n_runs=3)
    assert res["n_runs"] == 3 and len(res["runs"]) == 3
    assert res["score"] == max(r["score"] for r in res["runs"])
