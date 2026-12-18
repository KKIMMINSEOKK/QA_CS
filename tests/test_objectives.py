import random

import pytest

from cs_qa import CommunityModularity, EdgeSurplus
from cs_qa.datasets import karate

OBJS = [CommunityModularity, EdgeSurplus]


@pytest.mark.parametrize("cls", OBJS)
def test_polynomial_matches_score(cls):
    G = karate()
    obj = cls(G)
    rng = random.Random(0)
    for _ in range(50):
        S = rng.sample(list(G), rng.randint(1, 15))
        assert obj.polynomial_value(S) == pytest.approx(obj.score(S), abs=1e-12)


@pytest.mark.parametrize("cls", OBJS)
def test_step_bqm_energy_is_minus_score(cls):
    G = karate()
    obj = cls(G)
    rng = random.Random(1)
    for _ in range(20):
        S = rng.sample(list(G), rng.randint(1, 8))
        C = sorted({u for v in S for u in G[v]} - set(S))
        bqm = obj.step_bqm(S, C)
        for _ in range(10):
            X = {v: rng.randint(0, 1) for v in C}
            chosen = [v for v, x in X.items() if x]
            assert bqm.energy(X) == pytest.approx(-obj.score(S + chosen), abs=1e-12)
