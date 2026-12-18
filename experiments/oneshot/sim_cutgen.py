"""SA simulation of cut generation on Les Miserables (all queries). Usage: python experiments/oneshot/sim_cutgen.py   (writes results/sim_cutgen_sa.jsonl)"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from dwave.samplers import SimulatedAnnealingSampler

from cs_qa.datasets import les_miserables
from cutgen import cut_generation

G = les_miserables()
pen = json.load(open(HERE / "penalty_lm.json"))
opt = {r["query"]: r["opt"] for r in map(json.loads, open(ROOT / "data" / "opt_small.jsonl"))
       if r["graph"] == "les_miserables"}


def job(arg):
    i, q = arg
    P = round(3 * (pen[q]["Fmax"] - pen[q]["opt"])) / 3 + 1
    sa = SimulatedAnnealingSampler()
    c = [0]

    def fn(bqm):
        c[0] += 1
        return sa.sample(bqm, num_reads=100, seed=1000 * i + c[0])

    r = cut_generation(G, q, P, fn)
    r["opt"] = opt[q]
    r["P"] = P
    return r


if __name__ == "__main__":
    with Pool(8) as p:
        res = p.map(job, list(enumerate(G)), chunksize=1)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "sim_cutgen_sa.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
