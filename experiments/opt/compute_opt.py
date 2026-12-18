"""Exact optimum of connected edge-surplus community search (MILP) per query.

data/opt_small.jsonl was produced with this script for the six small graphs (every query
finished well inside the 600 s limit, so all values are proven optima).

Usage:
    python experiments/opt/compute_opt.py karate results/opt_karate.jsonl
    python experiments/opt/compute_opt.py dolphins results/opt_dolphins.jsonl --queries 0,1,2
Graph names: karate, les_miserables, or any <name> with data/graphs/<name>_lcc.txt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from cs_qa.datasets import from_spec, load_graph  # noqa: E402
from opt_cs import opt_edge_surplus  # noqa: E402


def graph(name):
    if name in ("karate", "les_miserables"):
        return from_spec(name)
    return load_graph(str(ROOT / "data" / "graphs" / f"{name}_lcc.txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("out")
    ap.add_argument("--queries", default="all", help="'all' or comma-separated node ids")
    ap.add_argument("--time-limit", type=float, default=600)
    a = ap.parse_args()
    G = graph(a.graph)
    cast = type(next(iter(G)))
    qs = list(G) if a.queries == "all" else [cast(q) for q in a.queries.split(",")]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for q in qs:
            t = time.time()
            C, v = opt_edge_surplus(G, q, time_limit=a.time_limit)
            f.write(json.dumps({"graph": a.graph, "query": q, "opt": v, "community": C,
                                "time": time.time() - t}, default=str) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
