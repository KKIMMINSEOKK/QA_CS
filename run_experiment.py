"""Run query-centred community search for every query node of a graph.

Examples:
    python run_experiment.py --graph karate --queries 0,33 --seed 0
    python run_experiment.py --graph data/graphs/jazz_lcc.txt \
        --queries $(cat data/graphs/jazz_queries.txt) --seed 0
    python run_experiment.py --graph karate --method lsoqc
    python run_experiment.py --graph les_miserables --backend qpu --max-qpu-seconds 10
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cs_qa import FrontierTooLarge, StepSampler, make_objective, search
from cs_qa.baselines import search_greedy_oqc, search_lsoqc
from cs_qa.datasets import from_spec


class SamplerBudgetExceeded(RuntimeError):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, help="karate | les_miserables | path to an edge list / .gml")
    ap.add_argument("--objective", default="edge_surplus", choices=["edge_surplus", "modularity"])
    ap.add_argument("--alpha", type=float, default=None, help="edge_surplus alpha (default 1/3)")
    ap.add_argument("--queries", default="all", help="'all' or comma-separated node ids")
    ap.add_argument("--method", default="qa", choices=["qa", "lsoqc", "greedyoqc"],
                    help="qa = proposed method; lsoqc = LocalSearchOQC; greedyoqc = GreedyOQC "
                         "(edge_surplus only, deterministic)")
    ap.add_argument("--n-runs", type=int, default=20, help="independent runs per query (qa, lsoqc)")
    ap.add_argument("--seed", type=int, default=None, help="seed for SA and tie-breaking")

    g = ap.add_argument_group("annealer")
    g.add_argument("--backend", default="sa", choices=["sa", "qpu", "exact"])
    g.add_argument("--solver", default=None, help="QPU solver name (default: any available)")
    g.add_argument("--num-reads", type=int, default=100)
    g.add_argument("--annealing-time", type=float, default=20.0, help="microseconds (QPU only)")
    g.add_argument("--max-vars", type=int, default=None,
                   help="largest QUBO allowed; a query that needs a larger one is recorded as "
                        "skipped_frontier_limit (default: no limit for SA, the clique-embedding "
                        "limit for the QPU; e.g. 175 to see which SA queries would fit on the QPU)")
    g.add_argument("--max-sampler-calls", type=int, default=None,
                   help="abort once this many QUBOs were sampled (QPU cost guard)")
    g.add_argument("--max-qpu-seconds", type=float, default=None,
                   help="abort once cumulative QPU access time reaches this (QPU cost guard)")

    g = ap.add_argument_group("method switches (defaults = main method)")
    g.add_argument("--tree-rebuild", action=argparse.BooleanOptionalAction, default=True,
                   help="rebuild the growth tree before every removal (--no-tree-rebuild: incremental tree)")
    g.add_argument("--removal-precheck", action=argparse.BooleanOptionalAction, default=True,
                   help="skip the removal QUBO when its coefficients prove no deletion helps")
    g.add_argument("--expand-prune", action=argparse.BooleanOptionalAction, default=None,
                   help="drop 2-hop look-ahead nodes that cannot be in an optimum (edge surplus). "
                        "Default: on, except with --expand-look-removal / --joint, where the rule "
                        "is not proven")
    g.add_argument("--removal-accept-equal", action="store_true",
                   help="accept removals that keep f unchanged (default: only strict increases)")
    g.add_argument("--max-expansions", type=int, default=50, help="per-run expansion cap")

    g = ap.add_argument_group("appendix variants")
    g.add_argument("--expand-look-removal", action="store_true",
                   help="A/E: expansion QUBO also anticipates deleting current leaves (only additions applied)")
    g.add_argument("--removal-look-expand", action="store_true",
                   help="A/R: removal QUBO also anticipates additions (only deletions applied; no precheck)")
    g.add_argument("--removal-look-hops", type=int, default=1,
                   help="with --removal-look-expand: addition variables within K hops of S")
    g.add_argument("--joint", action="store_true",
                   help="B-3: one QUBO per round with leaf-deletion variables; X1 added first, then "
                        "deletions applied greedily if S stays connected")
    g.add_argument("--joint-del-all", action="store_true",
                   help="with --joint: deletion variables for every S node except q")

    g = ap.add_argument_group("baselines")
    g.add_argument("--greedy-disconnected", action="store_true",
                   help="GreedyOQC as in the paper (result may be disconnected); default keeps q's component")
    g.add_argument("--t-max", type=int, default=50, help="LocalSearchOQC T_max")
    ap.add_argument("--out", default=None, help="output .jsonl (default: results/<auto>.jsonl)")
    args = ap.parse_args()

    G = from_spec(args.graph)
    obj_kwargs = {"alpha": args.alpha} if args.alpha is not None else {}
    objective = make_objective(args.objective, G, **obj_kwargs)
    if args.method == "greedyoqc":
        if args.objective != "edge_surplus":
            ap.error("--method greedyoqc supports only --objective edge_surplus")
        args.backend = "classical"
        sampler = None
    elif args.method == "lsoqc":
        args.backend = "classical"
        sampler = None
    else:
        sampler = StepSampler(args.backend, num_reads=args.num_reads,
                              annealing_time=args.annealing_time, max_vars=args.max_vars,
                              solver=args.solver, seed=args.seed)
    if sampler is not None and (args.max_sampler_calls is not None or args.max_qpu_seconds is not None):
        inner = sampler.sample

        def guarded(bqm):
            if args.max_sampler_calls is not None and sampler.n_calls >= args.max_sampler_calls:
                raise SamplerBudgetExceeded(f"reached {args.max_sampler_calls} sampler calls")
            if args.max_qpu_seconds is not None and sampler.qpu_access_time_us >= args.max_qpu_seconds * 1e6:
                raise SamplerBudgetExceeded(f"reached {args.max_qpu_seconds} s of QPU access time")
            return inner(bqm)
        sampler.sample = guarded

    queries = list(G.nodes()) if args.queries == "all" else [
        type(next(iter(G.nodes())))(x) for x in args.queries.split(",")]

    out = Path(args.out) if args.out else Path("results") / (
        f"{args.graph.replace(':', '_').replace('/', '_')}_{args.objective}"
        f"_{args.method}_{args.backend}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    header = {"type": "config", **vars(args), "n_nodes": G.number_of_nodes(),
              "n_edges": G.number_of_edges(), "objective_params": objective.params(),
              "sampler": sampler.describe() if sampler else None}
    rng_seed = args.seed
    counts = {}
    t0 = time.time()
    with out.open("w") as f:
        f.write(json.dumps(header) + "\n")
        for q in queries:
            tq = time.time()
            sa0 = sampler.sample_time_s if sampler else 0.0
            qp0 = sampler.qpu_access_time_us if sampler else 0.0
            try:
                if args.method == "greedyoqc":
                    res = search_greedy_oqc(G, q, alpha=objective.alpha,
                                            connected=not args.greedy_disconnected)
                elif args.method == "lsoqc":
                    res = search_lsoqc(G, q, alpha=getattr(objective, "alpha", None),
                                       t_max=args.t_max, n_runs=args.n_runs, seed=rng_seed,
                                       objective=objective.name)
                    rng_seed = None if rng_seed is None else rng_seed + 1
                else:
                    res = search(G, q, objective, sampler, n_runs=args.n_runs,
                                 max_expansions=args.max_expansions,
                                 tree_rebuild=args.tree_rebuild,
                                 removal_precheck=args.removal_precheck,
                                 expand_prune=args.expand_prune,
                                 removal_accept_equal=args.removal_accept_equal,
                                 expand_look_removal=args.expand_look_removal,
                                 removal_look_expand=args.removal_look_expand,
                                 removal_look_hops=args.removal_look_hops,
                                 joint=args.joint, joint_del_all=args.joint_del_all)
                res["status"] = "ok"
            except FrontierTooLarge as e:
                res = {"query": q, "status": "skipped_frontier_limit", "error": str(e)}
            except SamplerBudgetExceeded as e:
                print(f"stopping: {e}")
                break
            res["type"] = "query"
            res["wall_time_s"] = time.time() - tq
            res["sampler_time_s"] = (sampler.sample_time_s - sa0) if sampler else 0.0
            res["qpu_access_time_us"] = (sampler.qpu_access_time_us - qp0) if sampler else 0.0
            f.write(json.dumps(res, default=str) + "\n")
            f.flush()
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            print(f"q={q!s:>6}  status={res['status']:<22} size={res.get('size')!s:>4}  "
                  f"score={res.get('score')}")
        summary = {"type": "summary", "status_counts": counts,
                   "sampler_calls": sampler.n_calls if sampler else 0,
                   "qpu_access_time_us": sampler.qpu_access_time_us if sampler else 0.0,
                   "sampler_time_s": sampler.sample_time_s if sampler else 0.0,
                   "wall_time_s": time.time() - t0}
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
