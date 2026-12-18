"""Graphs used in the experiments.

Spec strings (for the CLI):
    karate
    les_miserables
    path/to/graph.{gml,edgelist,txt}     e.g. data/graphs/jazz_lcc.txt
All graphs are made simple, undirected and unweighted.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx


def _simple(G: nx.Graph) -> nx.Graph:
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    return H


def karate() -> nx.Graph:
    return _simple(nx.karate_club_graph())


def les_miserables() -> nx.Graph:
    return _simple(nx.les_miserables_graph())


def load_graph(path: str) -> nx.Graph:
    p = Path(path)
    if p.suffix == ".gml":
        G = nx.read_gml(p, label="id")
    else:
        G = nx.read_edgelist(p, nodetype=int, comments="#", data=False)
    return _simple(nx.Graph(G))


def from_spec(spec: str) -> nx.Graph:
    if spec == "karate":
        return karate()
    if spec == "les_miserables":
        return les_miserables()
    return load_graph(spec)
