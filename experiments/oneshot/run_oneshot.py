"""One-shot QA on the D-Wave QPU for unconstrained edge-surplus community search (Les Miserables).

  --method free : free_bqm (no connectivity) on DWaveCliqueSampler; per read take q's
                  connected component of the selected set.
  --method conn : connected_bqm (exact layer encoding, P = Fmax - OPT + 1) on a fixed
                  minorminer embedding (embeddings precomputed, see make_embeddings.py).
Per query: one QPU call with --num-reads reads. All reads are kept (as compact sets).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))

import networkx as nx

from cs_qa.datasets import les_miserables
from cs_qa.samplers import load_dotenv
from oneshot import connected_bqm, decode, free_bqm

ALPHA = 1 / 3


def f_of(G, S):
    k = len(S)
    return G.subgraph(S).number_of_edges() - ALPHA * k * (k - 1) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["free", "conn"])
    ap.add_argument("--queries", default="all")
    ap.add_argument("--num-reads", type=int, default=100)
    ap.add_argument("--annealing-time", type=float, default=20.0)
    ap.add_argument("--max-qpu-seconds", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    load_dotenv()
    from dwave.system import DWaveCliqueSampler, DWaveSampler, FixedEmbeddingComposite
    G = les_miserables()
    queries = list(G) if a.queries == "all" else a.queries.split(",")
    pen = json.load(open(HERE / "penalty_lm.json")) if a.method == "conn" else None
    embs = json.load(open(HERE / "embeddings_lm.json")) if a.method == "conn" else None
    if a.method == "free":
        sampler = DWaveCliqueSampler()
        solver = sampler.child.properties["chip_id"]
    else:
        child = DWaveSampler()
        solver = child.properties["chip_id"]

    used_us = 0.0
    with open(a.out, "w") as fo:
        fo.write(json.dumps({"type": "config", **vars(a), "solver": solver}) + "\n")
        for q in queries:
            if used_us >= a.max_qpu_seconds * 1e6:
                print("stopping: QPU budget reached"); break
            t0 = time.time()
            rec = {"type": "query", "query": q}
            if a.method == "free":
                bqm = free_bqm(G, q)
                ss = sampler.sample(bqm, num_reads=a.num_reads, annealing_time=a.annealing_time)
            else:
                P = round(3 * (pen[q]["Fmax"] - pen[q]["opt"])) / 3 + 1   # values are multiples of 1/3
                bqm, _, _ = connected_bqm(G, q, P)
                emb = {}
                for k, chain in embs[q].items():
                    emb[tuple(json.loads(k))] = chain
                emb = {(k[0], *k[1:]): v for k, v in emb.items()}
                sampler = FixedEmbeddingComposite(child, emb)
                ss = sampler.sample(bqm, num_reads=a.num_reads, annealing_time=a.annealing_time,
                                    return_embedding=True)
                rec["P"] = P
            ss.resolve()
            timing = ss.info.get("timing", {})
            used_us += float(timing.get("qpu_access_time", 0.0))
            reads = []
            for d in ss.data(["sample", "energy", "num_occurrences"]):
                S = decode(d.sample, q)
                conn = nx.is_connected(G.subgraph(S))
                comp = nx.node_connected_component(G.subgraph(S), q)
                reads.append({"S": sorted(S), "energy": float(d.energy), "n": int(d.num_occurrences),
                              "connected": conn, "f": f_of(G, S), "f_comp": f_of(G, comp),
                              "comp": sorted(comp)})
            if "chain_break_fraction" in ss.record.dtype.names:
                cbf = ss.record.chain_break_fraction
                rec["chain_break_mean"] = float((cbf * ss.record.num_occurrences).sum() / ss.record.num_occurrences.sum())
            rec.update({"n_vars": bqm.num_variables, "qpu_access_time_us": float(timing.get("qpu_access_time", 0.0)),
                        "timing": timing, "reads": reads, "wall_time_s": time.time() - t0})
            fo.write(json.dumps(rec, default=float) + "\n"); fo.flush()
            best = max((r["f_comp"] for r in reads), default=None)
            bestc = max((r["f"] for r in reads if r["connected"]), default=None)
            print(f"q={q} vars={bqm.num_variables} best_comp_f={best} best_connected_f={bestc} "
                  f"qpu={timing.get('qpu_access_time', 0) / 1e3:.1f}ms total={used_us / 1e6:.2f}s", flush=True)
        fo.write(json.dumps({"type": "summary", "qpu_access_time_us": used_us}) + "\n")
    print("QPU access time total: %.3f s" % (used_us / 1e6))


if __name__ == "__main__":
    main()
