"""Cut generation (lazy connectivity cuts) on the D-Wave QPU, Les Miserables, unconstrained.
Each round = one DWaveCliqueSampler call with --num-reads reads. P = Fmax - OPT + 1 (as in SA sim).
Usage: python experiments/oneshot/run_cutgen_qpu.py --max-qpu-seconds S --out F [--queries all|a,b]"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))

from cs_qa.datasets import les_miserables
from cs_qa.samplers import load_dotenv
from cutgen import cut_generation


class Budget(RuntimeError):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="all")
    ap.add_argument("--num-reads", type=int, default=100)
    ap.add_argument("--annealing-time", type=float, default=20.0)
    ap.add_argument("--max-qpu-seconds", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_dotenv()
    from dwave.system import DWaveCliqueSampler
    G = les_miserables()
    pen = json.load(open(HERE / "penalty_lm.json"))
    opt = {r["query"]: r["opt"] for r in map(json.loads, open(ROOT / "data" / "opt_small.jsonl"))
           if r["graph"] == "les_miserables"}
    sampler = DWaveCliqueSampler()
    queries = list(G) if a.queries == "all" else a.queries.split(",")
    used = [0.0]
    with open(a.out, "w") as fo:
        fo.write(json.dumps({"type": "config", **vars(a), "solver": sampler.child.properties["chip_id"]}) + "\n")
        for q in queries:
            if used[0] >= a.max_qpu_seconds * 1e6:
                print("stopping: QPU budget reached"); break
            P = round(3 * (pen[q]["Fmax"] - pen[q]["opt"])) / 3 + 1
            qt = []

            def fn(bqm):
                if used[0] >= a.max_qpu_seconds * 1e6:
                    raise Budget()
                ss = sampler.sample(bqm, num_reads=a.num_reads, annealing_time=a.annealing_time)
                ss.resolve()
                t = float(ss.info.get("timing", {}).get("qpu_access_time", 0.0))
                used[0] += t; qt.append(t)
                return ss

            t0 = time.time()
            try:
                r = cut_generation(G, q, P, fn)
            except Budget:
                print("stopping mid-query: QPU budget reached"); break
            r.update({"type": "query", "opt": opt[q], "P": P, "qpu_access_time_us": sum(qt),
                      "qpu_per_round_us": qt, "wall_time_s": time.time() - t0})
            fo.write(json.dumps(r, default=float) + "\n"); fo.flush()
            print(f"q={q} stop={r['stop']} rounds={r['n_rounds']} best_f={r['best_f']} opt={opt[q]} "
                  f"qpu={sum(qt)/1e3:.1f}ms total={used[0]/1e6:.2f}s", flush=True)
        fo.write(json.dumps({"type": "summary", "qpu_access_time_us": used[0]}) + "\n")
    print("QPU access time total: %.3f s" % (used[0] / 1e6))


if __name__ == "__main__":
    main()
