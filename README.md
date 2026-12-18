# Query-centred community search with quantum annealing

Given a graph G and a query node q, find a **connected** node set S that contains q and
maximises the edge surplus (the OQC objective of Tsourakakis et al., KDD 2013)

    f(S) = e[S] − α · |S|(|S|−1)/2,   α = 1/3,

where e[S] is the number of edges inside S. The optimisation is done by an annealer
(a D-Wave QPU, or simulated annealing as a stand-in), but never on a QUBO over the whole graph:
the search grows S from q and only ever sends small, local QUBOs to the annealer.

## Method

Starting from S = {q}, repeat until an expansion makes no progress:

1. **Expansion.** One QUBO whose variables are the 1-hop candidates N1 (neighbours of S) and
   the 2-hop look-ahead nodes N2. Nodes already in S become constants and linear terms.
   A read qualifies if it contains at least one 1-hop node and f of all its nodes,
   f(S ∪ X1 ∪ X2), exceeds f(S). The best qualifying read is taken, and only its 1-hop part
   X1 is added. If no read qualifies, the run stops.
2. **Pruning of look-ahead nodes.** Before annealing, a 2-hop node v is dropped if even its
   most favourable marginal gain is negative, (1 − α)·d_B(v) − α|S| < 0, where B = N1 ∪ N2.
   - Removing a node lowers its neighbours' d_B, so the rule is applied repeatedly
     (peeling) until nothing more drops.
   - This keeps the optimum of the expansion QUBO for every choice of 1-hop nodes
     (checked by brute force in `experiments/check_prune_bruteforce.py`).
3. **Removal.** One QUBO over the deletable nodes, the leaves (other than q) of a spanning
   tree of S. Deleting any set of leaves keeps S connected.
   - At most |X1| − 1 nodes are deleted, so S grows every round.
   - The best read is applied only if it increases f.
   - The tree is rebuilt before every round so that weakly attached nodes become leaves.
   - The QUBO is skipped when its coefficients prove that no deletion can help.

The answer is the best S visited. Connectivity comes from the move rules, not from penalty
terms: only neighbours are added and only tree leaves are deleted.

## Install

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

The QPU backend needs a D-Wave Leap token: copy `.env.example` to `.env` and fill in
`DWAVE_API_TOKEN` (`.env` is git-ignored). The SA and exact backends need no token.

## Quick start

```bash
python run_experiment.py --graph karate --queries 0,33 --n-runs 5 --seed 0 --out results/karate.jsonl
```

The defaults are the method above: edge surplus with α = 1/3, simulated annealing with
100 reads per call, and 20 runs per query. SA has no QUBO size limit. `--max-vars 175` makes a
query that needs a larger QUBO count as skipped, which shows what would fit on the QPU.

## Reproducing the experiments

All reported runs use `--n-runs 20 --seed 0`.

| Graphs | `--graph` | `--queries` |
|---|---|---|
| karate, Les Misérables | `karate`, `les_miserables` | `all` |
| dolphins, polbooks, adjnoun, football (all nodes) | `data/graphs/<name>_lcc.txt` | `$(cat data/graphs/<name>_queries.txt)` |
| jazz, C. elegans neural / metabolic, email-URV, email-Eu-core, ca-GrQc (50 sampled queries) | `data/graphs/<name>_lcc.txt` | `$(cat data/graphs/<name>_queries.txt)` |

**Switches.** Each part of the method can be turned off for comparison:

| flag | effect |
|---|---|
| `--no-tree-rebuild` | keep extending the tree instead of rebuilding it |
| `--no-removal-precheck` | always send the removal QUBO |
| `--no-expand-prune` | keep every 2-hop node in the expansion QUBO |
| `--removal-accept-equal` | also accept removals that leave f unchanged |

The results reported so far used `--removal-accept-equal`, the earlier default.

**Variants explored during development (kept for further experiments).**

| flag | effect |
|---|---|
| `--expand-look-removal` | the expansion QUBO also holds deletion variables for the current leaves; only additions are applied |
| `--removal-look-expand` | the removal QUBO also holds addition variables for nodes within `--removal-look-hops` of S; only deletions are applied |
| `--joint` | one QUBO per round with deletion variables; X1 is added first, then the read's deletions are applied greedily while S stays connected |
| `--joint-del-all` | with `--joint`: every S node except q is a deletion candidate, not only tree leaves |

With `--expand-look-removal` or `--joint`, pruning is off unless `--expand-prune` is given,
because the pruning rule is proven only for a fixed S.

**Baselines (KDD 2013).** Same `--graph` and `--queries`, plus:

- `--method lsoqc` for LocalSearchOQC (20 runs)
- `--method greedyoqc` for GreedyOQC (by default it keeps q's connected component)

LocalSearchOQC iterates over sets of nodes. On graphs with string node names
(Les Misérables), the iteration order depends on Python's hash seed. Set `PYTHONHASHSEED=0`
for repeatable runs.

**Other objective.** `--objective modularity` uses single-community modularity in the same
search (no pruning) and in LocalSearchOQC.

**Optimum.** Exact optima for the six small graphs (505 queries, MILP) are in
`data/opt_small.jsonl`. `experiments/opt/compute_opt.py` recomputes them.

**QPU.** Use `--backend qpu`. Set `--max-qpu-seconds` and/or `--max-sampler-calls` to cap
QPU usage.

### Output

Each run writes one JSON line per record:

- a `config` line with all arguments
- one `query` line per query:
  - best `score` and `community` over the runs
  - per-run details in `runs`: every step's candidates, additions and deletions, and timings
- a final `summary` line

## Repository layout

```
cs_qa/                 the method and the baselines
  search.py            search loop (expansion, removal, answer)
  steps.py             growth tree, expansion QUBO and pruning, removal QUBO and skip test
  baselines.py         LocalSearchOQC, GreedyOQC
  objectives.py        edge surplus and modularity as QUBOs
  samplers.py          SA / QPU / exact backends
  datasets.py          built-in and file graphs
run_experiment.py      command-line entry point
tests/                 pytest suite
data/                  processed graphs, query lists, exact optima (see data/README.md)
experiments/           OPT computation, pruning check, one-shot QUBO baselines (see experiments/README.md)
```

## Tests

```bash
pytest -q
```

## References

- C. Tsourakakis, F. Bonchi, A. Gionis, F. Gullo, M. Tsiarli. *Denser than the densest
  subgraph: extracting optimal quasi-cliques with quality guarantees.* KDD 2013
  (edge surplus, LocalSearchOQC, GreedyOQC).
- Dataset sources are listed in [data/README.md](data/README.md).
