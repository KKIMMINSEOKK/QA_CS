"""Precompute minorminer embeddings of connected_bqm (Les Miserables, all queries) into
Advantage_system6 (working graph in advantage_system6_graph.json). Classical only; overwrites
embeddings_lm.json. Usage: python experiments/oneshot/make_embeddings.py <workers> <timeout_s> <max_vars> <n_seeds>"""
import json
import statistics as st
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import minorminer  # noqa: E402
import networkx as nx  # noqa: E402

from cs_qa.datasets import les_miserables
from oneshot import connected_bqm

G = les_miserables()
_T = json.load(open(HERE / "advantage_system6_graph.json"))
T = nx.Graph()
T.add_nodes_from(_T["nodes"])
T.add_edges_from(_T["edges"])
TIMEOUT = int(sys.argv[2])
MAXV = int(sys.argv[3])
NSEEDS = int(sys.argv[4])
PEN = json.load(open(HERE / "penalty_lm.json"))


def job(q):
    bqm = connected_bqm(G, q, 1.0)[0]
    src = list(bqm.quadratic)
    t = time.time()
    for seed in range(NSEEDS):
        emb = minorminer.find_embedding(src, T.edges(), timeout=TIMEOUT, random_seed=seed)
        if emb and len(emb) == bqm.num_variables:
            ch = [len(c) for c in emb.values()]
            info = {"vars": bqm.num_variables, "qubits": sum(ch), "maxchain": max(ch),
                    "meanchain": st.mean(ch), "seed": seed, "time_s": time.time() - t}
            print(q, info, flush=True)
            return q, {json.dumps(list(k)): list(map(int, c)) for k, c in emb.items()}, info
    print(q, "FAILED", flush=True)
    return q, None, {"vars": bqm.num_variables, "failed": True, "time_s": time.time() - t}


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p:
        res = p.map(job, [q for q in G if PEN[q]["vars"] <= MAXV], chunksize=1)
    json.dump({q: e for q, e, _ in res if e}, open(HERE / "embeddings_lm.json", "w"))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({q: i for q, _, i in res}, open(ROOT / "results" / "embeddings_lm_info.json", "w"))
    print("embedded", sum(e is not None for _, e, _ in res), "/", len(res))
