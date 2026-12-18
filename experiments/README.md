# Experiments

Scripts that support the main results but are not part of the `cs_qa` package.
Run them from the repository root. Outputs go to `results/`, which is git-ignored.

## Pruning check

`check_prune_bruteforce.py` checks the look-ahead pruning rule (`--expand-prune`) by brute force
on 400 random instances. For every choice of 1-hop nodes, the best value over the 2-hop nodes is
the same with and without pruning, and no maximiser uses a pruned node. It takes about 15 s.

## Exact optimum (`opt/`)

- `opt_cs.py`: MILP for connected edge-surplus community search containing q, solved with
  `scipy.optimize.milp`. Connectivity is modelled with a single-commodity flow. Also contains
  brute-force references for tiny graphs.
- `compute_opt.py`: runs it per query. `data/opt_small.jsonl` was produced with it.

```bash
python experiments/opt/compute_opt.py dolphins results/opt_dolphins.jsonl
```

## One-shot QUBO baselines on Les Misérables (`oneshot/`)

These baselines put the whole graph into the annealer instead of growing S locally. They were run
on Les Misérables (all 77 queries), both with SA and on the D-Wave QPU (Advantage_system6).

| method | encoding | answer |
|---|---|---|
| free | one QUBO over all nodes, no connectivity constraint | q's connected component of each read |
| conn | exact layer encoding of connectivity with penalty P = Fmax − OPT + 1 | best connected read |
| cut generation | free QUBO plus lazily added connectivity cuts, one annealer call per round | best connected read over all rounds |

Files:
- `oneshot.py`, `cutgen.py`: the encodings
- `compute_penalty.py`
  - `small`: checks on random small graphs that the layer encoding is exact
  - `lm`: computes Fmax and P for every query and writes `penalty_lm.json`
- `sim_oneshot.py`, `sim_cutgen.py`: SA runs (100 reads per call, 8 processes)
- `make_embeddings.py`: minorminer embeddings of the `conn` QUBOs into the Advantage_system6
  working graph (`advantage_system6_graph.json`). Writes `embeddings_lm.json`.
- `run_oneshot.py`, `run_cutgen_qpu.py`: QPU runs. They need a token in `.env` and a
  required `--max-qpu-seconds` budget. The stored embeddings only fit Advantage_system6.

```bash
python experiments/oneshot/sim_oneshot.py
python experiments/oneshot/sim_cutgen.py
python experiments/oneshot/run_oneshot.py --method free --max-qpu-seconds 5 --out results/qpu_free.jsonl
```

Les Misérables nodes are strings, so set iteration order depends on Python's hash seed. Cut
generation can therefore take different rounds from run to run. Set `PYTHONHASHSEED=0` for
repeatable runs. The main method (`run_experiment.py`) does not depend on the hash seed.
