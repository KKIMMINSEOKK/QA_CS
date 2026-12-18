"""Sampler backends for the per-step QUBO.

* ``qpu``   -- D-Wave QPU through DWaveCliqueSampler (cached clique embedding,
               default chain strength = uniform torque compensation, chain breaks
               resolved by majority vote), as in the TNSE hierarchical-annealing paper.
* ``sa``    -- classical simulated annealing (dwave-samplers), for development.
* ``exact`` -- brute force (dimod.ExactSolver), only for tiny frontiers / tests.

The D-Wave API token is read from the environment variable DWAVE_API_TOKEN,
which is populated from the project's ``.env`` file if present (see .env.example).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import dimod

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class FrontierTooLarge(RuntimeError):
    pass


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing env vars take precedence."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def solve_bqm_milp(bqm: dimod.BinaryQuadraticModel) -> dict:
    """Exact minimisation of a BINARY BQM via MILP (McCormick linearisation,
    only the side each coupling's sign needs). Used by experiments/oneshot."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    var = list(bqm.variables)
    idx = {v: i for i, v in enumerate(var)}
    quad = [(idx[u], idx[v], b) for (u, v), b in bqm.quadratic.items() if b != 0]
    n, k = len(var), len(quad)
    c = np.zeros(n + k)
    for v, a in bqm.linear.items():
        c[idx[v]] = a
    rows = sum(2 if b < 0 else 1 for _, _, b in quad)
    A = lil_matrix((rows, n + k))
    lo, hi = np.full(rows, -np.inf), np.zeros(rows)
    r = 0
    for t, (i, j, b) in enumerate(quad):
        y = n + t
        c[y] = b
        if b < 0:                          # minimiser pushes y up: y <= x_i, y <= x_j
            A[r, y], A[r, i] = 1, -1; r += 1
            A[r, y], A[r, j] = 1, -1; r += 1
        else:                              # minimiser pushes y down: y >= x_i + x_j - 1
            A[r, i], A[r, j], A[r, y] = 1, 1, -1; hi[r] = 1; r += 1
    integrality = np.r_[np.ones(n), np.zeros(k)]
    res = milp(c, integrality=integrality, bounds=Bounds(0, 1),
               constraints=LinearConstraint(A.tocsr(), lo, hi) if rows else None)
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    return {v: int(round(res.x[idx[v]])) for v in var}


class StepSampler:
    """Uniform wrapper: ``sample(bqm)`` -> SampleSet, plus bookkeeping.

    max_vars: a QUBO with more variables raises FrontierTooLarge. Default: no limit for SA, the largest clique embedding for the QPU, 20 for the exact solver."""

    def __init__(self, backend: str = "sa", num_reads: int = 100,
                 annealing_time: float = 20.0, max_vars: int | None = None,
                 solver: str | None = None, seed: int | None = None):
        self.backend = backend
        self.num_reads = num_reads
        self.annealing_time = annealing_time
        self.seed = seed
        self.n_calls = 0
        self.qpu_access_time_us = 0.0
        self.sample_time_s = 0.0        # wall time spent inside sampler calls

        if backend == "qpu":
            load_dotenv()
            from dwave.system import DWaveCliqueSampler
            config = {"solver": solver} if solver else {}
            self._sampler = DWaveCliqueSampler(**config)
            self.solver_name = self._sampler.child.properties.get("chip_id", solver)
            limit = self._sampler.largest_clique_size
            self.max_vars = min(limit, max_vars) if max_vars else limit
        elif backend == "sa":
            from dwave.samplers import SimulatedAnnealingSampler
            self._sampler = SimulatedAnnealingSampler()
            self.solver_name = "SimulatedAnnealingSampler"
            self.max_vars = max_vars
        elif backend == "exact":
            self._sampler = dimod.ExactSolver()
            self.solver_name = "ExactSolver"
            self.max_vars = min(max_vars or 20, 20)
        else:
            raise ValueError(f"unknown backend {backend!r}")

    def sample(self, bqm: dimod.BinaryQuadraticModel) -> dimod.SampleSet:
        t0 = time.perf_counter()
        try:
            return self._sample(bqm)
        finally:
            self.sample_time_s += time.perf_counter() - t0

    def _sample(self, bqm: dimod.BinaryQuadraticModel) -> dimod.SampleSet:
        if self.max_vars is not None and bqm.num_variables > self.max_vars:
            raise FrontierTooLarge(
                f"QUBO with {bqm.num_variables} variables exceeds the limit {self.max_vars}")
        self.n_calls += 1
        if self.backend == "qpu":
            ss = self._sampler.sample(bqm, num_reads=self.num_reads,
                                      annealing_time=self.annealing_time)
            ss.resolve()
            timing = ss.info.get("timing", {})
            self.qpu_access_time_us += float(timing.get("qpu_access_time", 0.0))
            return ss
        if self.backend == "sa":
            seed = None if self.seed is None else self.seed + self.n_calls
            return self._sampler.sample(bqm, num_reads=self.num_reads, seed=seed)
        return self._sampler.sample(bqm)

    def describe(self) -> dict:
        return {"backend": self.backend, "solver": self.solver_name,
                "num_reads": self.num_reads, "annealing_time_us": self.annealing_time,
                "max_vars": self.max_vars}
