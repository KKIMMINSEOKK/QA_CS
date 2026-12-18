"""SA (100 reads, 1 call) for the one-shot QUBOs on Les Miserables, all queries.
free : best f of q's connected component over reads.
conn : exact layer encoding; best f over reads whose S is connected (fallback: q's component).
Usage: python experiments/oneshot/sim_oneshot.py   (writes results/sim_oneshot_sa.jsonl)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import networkx as nx
from dwave.samplers import SimulatedAnnealingSampler

from cs_qa.datasets import les_miserables
from oneshot import connected_bqm, decode, free_bqm

G = les_miserables()
pen = json.load(open(HERE / "penalty_lm.json"))


def f_of(S):
    k = len(S)
    return G.subgraph(S).number_of_edges() - k * (k - 1) / 6


def job(arg):
    i, q, method = arg
    t = time.time()
    if method == "free":
        bqm = free_bqm(G, q)
    else:
        P = round(3 * (pen[q]["Fmax"] - pen[q]["opt"])) / 3 + 1
        bqm = connected_bqm(G, q, P)[0]
    ss = SimulatedAnnealingSampler().sample(bqm, num_reads=100, seed=7000 + i)
    best_comp, best_conn, n_conn = None, None, 0
    for d in ss.data(["sample"]):
        S = decode(d.sample, q)
        comp = nx.node_connected_component(G.subgraph(S), q)
        fc = f_of(comp)
        best_comp = fc if best_comp is None else max(best_comp, fc)
        if len(comp) == len(S):
            n_conn += 1
            best_conn = fc if best_conn is None else max(best_conn, fc)
    return {"method": method, "query": q, "vars": bqm.num_variables, "best_comp": best_comp,
            "best_conn": best_conn, "n_conn_reads": n_conn, "time_s": time.time() - t}


if __name__ == "__main__":
    jobs = [(i, q, m) for m in ("conn", "free") for i, q in enumerate(G)]
    with Pool(8) as p:
        res = p.map(job, jobs, chunksize=1)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "sim_oneshot_sa.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
