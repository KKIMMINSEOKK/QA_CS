# Data

## Graphs

`graphs/<name>_lcc.txt` is the largest connected component of each network, made undirected
and simple, with nodes relabelled 0..n−1 in sorted order of the original ids (one edge `u v`
per line). `graphs/<name>_queries.txt` is the comma-separated list of query nodes:

- every node for graphs with at most 120 nodes
- otherwise 50 nodes drawn with `random.Random(0).sample(sorted(nodes), 50)`

karate and Les Misérables are not stored here. They are loaded from networkx
(`--graph karate`, `--graph les_miserables`), and every node is a query.

`prepare_graphs.py` downloads the raw files into `data/raw/` and rebuilds both files for every
graph. The output is byte-identical to the committed files.

Keep the edge order as it is: networkx's node order follows the file and is used to break ties,
so reordering the lines can change results.

| name | nodes | edges | queries | source |
|---|---:|---:|---:|---|
| karate | 34 | 78 | 34 | networkx (Zachary 1977) |
| les_miserables | 77 | 254 | 77 | networkx (Knuth 1993) |
| dolphins | 62 | 159 | 62 | Newman's network data: Lusseau et al., Behav. Ecol. Sociobiol. 2003 |
| polbooks | 105 | 441 | 105 | Newman's network data: V. Krebs, unpublished |
| adjnoun | 112 | 425 | 112 | Newman's network data: Newman, Phys. Rev. E 2006 |
| football | 115 | 613 | 115 | Newman's network data: Girvan & Newman, PNAS 2002 |
| celegans_neural | 297 | 2,148 | 50 | Newman's network data: Watts & Strogatz, Nature 1998 |
| jazz | 198 | 2,742 | 50 | Arenas' network data: Gleiser & Danon, Adv. Complex Syst. 2003 |
| celegans_metabolic | 453 | 2,025 | 50 | Arenas' network data: Duch & Arenas, Phys. Rev. E 2005 |
| email_urv | 1,133 | 5,451 | 50 | Arenas' network data: Guimerà et al., Phys. Rev. E 2003 |
| email_eu_core | 986 | 16,064 | 50 | SNAP: Leskovec et al., TKDD 2007; Yin et al., KDD 2017 |
| ca_grqc | 4,158 | 13,422 | 50 | SNAP: Leskovec et al., TKDD 2007 |

Download locations:
- Newman's network data: https://websites.umich.edu/~mejn/netdata/
- Arenas' network data: https://deim.urv.cat/~alexandre.arenas/data/xarxes/
- SNAP: https://snap.stanford.edu/data/

## Exact optima

`opt_small.jsonl` gives the exact optimum for every query of the
six small graphs (505 queries). Each line has the form:

```
{"graph": ..., "query": ..., "opt": f(S*), "community": S*}
```

The values were computed with the MILP in `experiments/opt/`. Every query finished within the
600 s limit, so every value is a proven optimum.
