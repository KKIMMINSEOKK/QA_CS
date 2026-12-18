"""Pluggable community-search objectives.

An objective has to provide two things:

* ``score(S)``      -- the exact value f(S) (higher is better). Used for the final
                       choice among candidate communities and for reporting.
* ``step_bqm(S, C)`` -- a BQM over the frontier candidates C (binary x_v, v in C)
                       whose energy is (ideally exactly) ``-f(S ∪ X)`` where
                       X = {v in C : x_v = 1}. The nodes of S are clamped to 1.

There are no penalty terms: the search guarantees connectivity by its move rules
(additions are neighbours of S, deletions are tree leaves), so every step QUBO is
the objective alone.

Objectives that are exactly quadratic in the indicator vector should subclass
:class:`QuadraticObjective` and only define the coefficients; the clamping of S
is done once, generically, there. Non-quadratic objectives (ratios etc.) can
subclass :class:`Objective` directly and return a surrogate BQM from
``step_bqm`` while keeping ``score`` exact.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, Type

import dimod
import networkx as nx


class Objective(ABC):
    name: str = "objective"

    def __init__(self, G: nx.Graph):
        if G.is_directed():
            raise ValueError("only undirected graphs are supported")
        self.G = G

    @abstractmethod
    def score(self, S: Iterable) -> float:
        """Exact objective value f(S)."""

    @abstractmethod
    def step_bqm(self, S: Iterable, candidates: Iterable) -> dimod.BinaryQuadraticModel:
        """BQM (to be minimised) over ``candidates`` with S clamped to 1."""

    def params(self) -> dict:
        return {}


class QuadraticObjective(Objective):
    """f(x) = c0 + sum_i a_i x_i + sum_{i<j} b_ij x_i x_j  over all nodes."""

    def constant(self) -> float:
        return 0.0

    @abstractmethod
    def linear(self, i) -> float:
        """a_i"""

    @abstractmethod
    def quadratic(self, i, j) -> float:
        """b_ij for i != j (symmetric)."""

    def polynomial_value(self, S: Iterable) -> float:
        """f evaluated through the coefficients (used to cross-check ``score``)."""
        S = list(dict.fromkeys(S))
        val = self.constant() + sum(self.linear(i) for i in S)
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                val += self.quadratic(S[a], S[b])
        return val

    def step_bqm(self, S, candidates):
        S = list(dict.fromkeys(S))
        C = [v for v in dict.fromkeys(candidates) if v not in set(S)]
        bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
        # energy = -f, so every coefficient is negated
        bqm.offset = -self.polynomial_value(S)
        for v in C:
            bqm.add_linear(v, -(self.linear(v) + sum(self.quadratic(s, v) for s in S)))
        for a in range(len(C)):
            for b in range(a + 1, len(C)):
                w = self.quadratic(C[a], C[b])
                if w != 0.0:
                    bqm.add_quadratic(C[a], C[b], -w)
        return bqm


class CommunityModularity(QuadraticObjective):
    """Modularity contribution of a single community S:

        Q(S) = (1/2m) * sum_{i,j in S} (A_ij - k_i k_j / 2m)
             = e[S]/m - (vol(S) / 2m)^2

    where e[S] is the number of internal edges and vol(S) the degree sum.
    Degrees and m are taken from the whole graph G.
    """

    name = "modularity"

    def __init__(self, G):
        super().__init__(G)
        self.m = G.number_of_edges()
        if self.m == 0:
            raise ValueError("graph has no edges")
        self.deg = dict(G.degree())

    def score(self, S):
        S = set(S)
        e_in = self.G.subgraph(S).number_of_edges()
        vol = sum(self.deg[v] for v in S)
        return e_in / self.m - (vol / (2 * self.m)) ** 2

    def linear(self, i):
        # diagonal term of the double sum (A_ii = 0)
        return -(self.deg[i] ** 2) / (4 * self.m ** 2)

    def quadratic(self, i, j):
        a_ij = 1.0 if self.G.has_edge(i, j) else 0.0
        return 2 * (a_ij - self.deg[i] * self.deg[j] / (2 * self.m)) / (2 * self.m)


class EdgeSurplus(QuadraticObjective):
    """Edge surplus of Tsourakakis et al., KDD'13 (optimal quasi-cliques):

        f_alpha(S) = e[S] - alpha * C(|S|, 2),   alpha = 1/3 by default.
    """

    name = "edge_surplus"

    def __init__(self, G, alpha: float = 1.0 / 3.0):
        super().__init__(G)
        self.alpha = alpha

    def params(self):
        return {"alpha": self.alpha}

    def score(self, S):
        S = set(S)
        n = len(S)
        return self.G.subgraph(S).number_of_edges() - self.alpha * n * (n - 1) / 2

    def linear(self, i):
        return 0.0

    def quadratic(self, i, j):
        return (1.0 if self.G.has_edge(i, j) else 0.0) - self.alpha


OBJECTIVES: Dict[str, Type[Objective]] = {
    CommunityModularity.name: CommunityModularity,
    EdgeSurplus.name: EdgeSurplus,
}


def register_objective(cls: Type[Objective]) -> Type[Objective]:
    """Decorator to make a new objective selectable by name."""
    OBJECTIVES[cls.name] = cls
    return cls


def make_objective(name: str, G: nx.Graph, **kwargs) -> Objective:
    try:
        return OBJECTIVES[name](G, **kwargs)
    except KeyError:
        raise ValueError(f"unknown objective {name!r}; available: {sorted(OBJECTIVES)}")
