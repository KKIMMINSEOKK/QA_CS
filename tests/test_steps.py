import itertools
import random

import networkx as nx
import pytest

from cs_qa import CommunityModularity, EdgeSurplus
from cs_qa import steps as st
from cs_qa.datasets import karate


@pytest.mark.parametrize("cls", [EdgeSurplus, CommunityModularity])
def test_removal_bqm_energy(cls):
    G = karate()
    obj = cls(G)
    rng = random.Random(0)
    for _ in range(30):
        S = rng.sample(list(G), rng.randint(3, 12))
        leaves = rng.sample(S[1:], rng.randint(1, len(S) - 1))
        bqm = st.removal_bqm(obj, S, leaves)
        for _ in range(10):
            y = {v: rng.randint(0, 1) for v in leaves}
            kept = [v for v in S if not y.get(v, 0)]
            assert bqm.energy(y) == pytest.approx(-obj.score(kept), abs=1e-12)


@pytest.mark.parametrize("cls", [EdgeSurplus, CommunityModularity])
def test_joint_bqm_energy(cls):
    G = karate()
    obj = cls(G)
    rng = random.Random(2)
    for _ in range(30):
        S = rng.sample(list(G), rng.randint(3, 10))
        leaves = rng.sample(S[1:], rng.randint(1, len(S) - 1))
        adds = rng.sample([v for v in G if v not in S], 5)
        bqm = st.joint_bqm(obj, S, leaves, adds)
        for _ in range(10):
            z = {v: rng.randint(0, 1) for v in leaves + adds}
            T = [v for v in S if not z.get(v, 0) or v not in leaves] + [u for u in adds if z[u]]
            assert bqm.energy(z) == pytest.approx(-obj.score(T), abs=1e-12)


def test_removal_certified_empty_is_sound():
    """Whenever the skip test fires, no deletion set within the cap keeps f (brute force)."""
    rng = random.Random(3)
    n_fired = 0
    for _ in range(300):
        G = nx.gnp_random_graph(rng.randint(6, 12), rng.uniform(0.2, 0.7), seed=rng.randint(0, 10**6))
        if not nx.is_connected(G):
            continue
        obj = EdgeSurplus(G)
        S = list(G)[: rng.randint(3, len(G))]
        if not nx.is_connected(G.subgraph(S)):
            continue
        leaves = S[1:][: rng.randint(1, min(6, len(S) - 1))]
        cap = rng.choice([None, 1, 2, 3])
        if st.removal_certified_empty(st.removal_bqm(obj, S, leaves), cap):
            n_fired += 1
            f0 = obj.score(S)
            for k in range(1, (cap or len(leaves)) + 1):
                for Y in itertools.combinations(leaves, k):
                    assert obj.score([v for v in S if v not in Y]) < f0 - 1e-9
    assert n_fired > 0


def test_assign_parents_priority():
    # q=0 ; S_before = {0,1,2}, 1 already has a child (2); batch X = {3,4}
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 3), (2, 4), (3, 4)])
    parent = {0: None, 1: 0, 2: 1}
    children = {0: {1}, 1: {2}, 2: set()}
    st.assign_parents(G, {0, 1, 2}, [4, 3], 0, parent, children, {v: v for v in G})
    assert parent[3] == 1          # 1 had children before the batch (beats 2)
    assert parent[4] == 2          # only neighbour of 4 inside S_before


def test_assign_parents_random_ties_keep_priority():
    # 1 had children; x=3 is adjacent to 0 and 1 (both priority 0) and to 2 (priority 2)
    G = nx.Graph([(0, 1), (1, 2), (0, 3), (1, 3), (2, 3)])
    seen = set()
    for seed in range(30):
        parent = {0: None, 1: 0, 2: 1}
        children = {0: {1}, 1: {2}, 2: set()}
        st.assign_parents(G, {0, 1, 2}, [3], 0, parent, children, {v: v for v in G},
                          random.Random(seed))
        assert parent[3] in (0, 1)
        seen.add(parent[3])
    assert seen == {0, 1}


def test_rebuild_tree_is_spanning_tree():
    G = karate()
    rng = random.Random(4)
    order = {v: i for i, v in enumerate(G)}
    for _ in range(30):
        q = rng.choice(list(G))
        S = [q]
        for _ in range(rng.randint(1, 20)):
            S.append(rng.choice(sorted({u for v in S for u in G[v]} - set(S))))
        parent, children = {}, {}
        st.rebuild_tree(G, S, q, parent, children, order)
        assert set(parent) == set(S) and parent[q] is None
        T = nx.Graph((v, p) for v, p in parent.items() if p is not None)
        assert all(G.has_edge(v, p) for v, p in T.edges())
        assert T.number_of_edges() == len(S) - 1 and (len(S) == 1 or nx.is_connected(T))
        for v in S:                         # deleting any set of leaves keeps S connected
            if v != q and not children[v]:
                assert nx.is_connected(G.subgraph([u for u in S if u != v]))


def test_prune_lookahead_preserves_every_1hop_optimum():
    a = 1 / 3
    rng = random.Random(5)
    n_pruned = 0
    for _ in range(60):
        G = nx.gnp_random_graph(rng.randint(8, 16), rng.uniform(0.15, 0.45), seed=rng.randint(0, 10**6))
        if not nx.is_connected(G):
            continue
        obj = EdgeSurplus(G, alpha=a)
        S = {0}
        for _ in range(rng.randint(0, 5)):
            S.add(rng.choice(sorted({u for v in S for u in G[v]} - S)))
        N1 = {u for v in S for u in G[v]} - S
        N2 = sorted({w for u in N1 for w in G[u]} - S - N1)
        if not N1 or not N2 or len(N1) > 5 or len(N2) > 8:
            continue
        kept = st.prune_lookahead(G, len(S), N1, N2, a)
        n_pruned += len(N2) > len(kept)

        def best(Y, C):
            return max(obj.score(list(S | set(Y) | set(Z)))
                       for k in range(len(C) + 1) for Z in itertools.combinations(C, k))
        for r in range(len(N1) + 1):
            for Y in itertools.combinations(sorted(N1), r):
                assert best(Y, N2) == pytest.approx(best(Y, kept), abs=1e-9)
    assert n_pruned > 0


def test_greedy_connected_deletions_keep_connectivity():
    G = karate()
    rng = random.Random(6)
    order = {v: i for i, v in enumerate(G)}
    for _ in range(50):
        q = rng.choice(list(G))
        T = [q]
        for _ in range(rng.randint(3, 15)):
            T.append(rng.choice(sorted({u for v in T for u in G[v]} - set(T))))
        D = rng.sample(T[1:], rng.randint(1, len(T) - 1))
        cap = rng.choice([None, 1, 2, 4])
        out = st.greedy_connected_deletions(G, T, q, D, cap, order)
        assert set(out) <= set(D) and q not in out
        assert cap is None or len(out) <= cap
        assert nx.is_connected(G.subgraph([v for v in T if v not in out]))


def test_pick_max_ties():
    items = ["a", "b", "c", "d"]
    key = {"a": 1.0, "b": 3.0, "c": 3.0 + 1e-12, "d": 2.0}.__getitem__
    assert st.pick_max(items, key) == "c"                    # exact max, no rng
    rng = random.Random(0)
    assert {st.pick_max(items, key, rng) for _ in range(50)} == {"b", "c"}
