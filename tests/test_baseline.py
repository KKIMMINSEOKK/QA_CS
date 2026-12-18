import random

import networkx as nx
import pytest

from cs_qa import EdgeSurplus
from cs_qa.baselines import greedy_oqc, local_search_oqc, local_search_oqc_modularity, search_lsoqc
from cs_qa import CommunityModularity
from cs_qa.datasets import karate

GRAPHS = [karate(), nx.powerlaw_cluster_graph(80, 3, 0.3, seed=1), nx.barbell_graph(6, 3)]
IDS = ["karate", "powerlaw", "barbell"]


@pytest.mark.parametrize("G", GRAPHS, ids=IDS)
def test_lsoqc_runs_connected_and_scored_correctly(G):
    obj = EdgeSurplus(G)
    rng = random.Random(0)
    for q in list(G)[:15]:
        r = local_search_oqc(G, q, rng=rng)
        sizes = r["trajectory_sizes"]
        assert all(abs(a - b) == 1 for a, b in zip(sizes, sizes[1:]))
        C = r["community"]
        assert q in C and nx.is_connected(G.subgraph(C))
        assert r["score"] == pytest.approx(obj.score(C))


def test_lsoqc_modularity_scored_correctly():
    G = karate()
    obj = CommunityModularity(G)
    rng = random.Random(0)
    for q in list(G)[:10]:
        r = local_search_oqc_modularity(G, q, rng=rng)
        C = r["community"]
        assert q in C and nx.is_connected(G.subgraph(C))
        assert r["score"] == pytest.approx(obj.score(C))


def test_lsoqc_search_best_of_runs():
    G = karate()
    res = search_lsoqc(G, 0, n_runs=5, seed=0)
    assert res["n_runs"] == 5 and res["score"] == max(r["score"] for r in res["runs"])


def _greedy_direct_connected(G, q, alpha=1 / 3):
    """Reference for the connected GreedyOQC: peel inside q's component only (BFS after each removal)."""
    idx = {v: i for i, v in enumerate(G)}
    S = set(nx.node_connected_component(G, q))
    best = (float("-inf"), None)
    while True:
        k = len(S)
        f = G.subgraph(S).number_of_edges() - alpha * k * (k - 1) / 2
        if f > best[0]:
            best = (f, set(S))
        cand = [v for v in S if v != q]
        if not cand:
            return best
        H = G.subgraph(S)
        v = min(cand, key=lambda x: (H.degree(x), idx[x]))
        S = set(nx.node_connected_component(G.subgraph(S - {v}), q))


@pytest.mark.parametrize("G", GRAPHS, ids=IDS)
def test_greedy_oqc_connected_matches_direct_peeling(G):
    obj = EdgeSurplus(G)
    for q in list(G)[:15]:
        r = greedy_oqc(G, q)
        f_ref, _ = _greedy_direct_connected(G, q)
        assert r["score"] == pytest.approx(f_ref)
        C = r["community"]
        assert q in C and nx.is_connected(G.subgraph(C))
        assert r["score"] == pytest.approx(obj.score(C))


def test_greedy_oqc_disconnected_is_paper_algorithm():
    # two K5's joined by a path q-a-b-c; q on the path: paper version keeps both cliques
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    G.add_edges_from([(0, "a"), ("a", "q"), ("q", "b"), ("b", 5)])
    r = greedy_oqc(G, "q", connected=False)
    obj = EdgeSurplus(G)
    assert "q" in r["community"] and r["score"] == pytest.approx(obj.score(r["community"]))
    k = len(G)
    assert r["score"] >= G.number_of_edges() - k * (k - 1) / 6 - 1e-9
