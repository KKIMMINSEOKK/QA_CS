"""Download the raw networks and rebuild data/graphs/ (<name>_lcc.txt and <name>_queries.txt).

Processing: undirected, simple (self-loops and multi-edges removed), largest connected component,
nodes relabelled to 0..n-1 in sorted order of the original ids.

Queries: every node if the LCC has at most 120 nodes, otherwise 50 nodes drawn with
random.Random(0).sample(sorted(nodes), 50).

The line order of the edge files matters for reproducing the experiments exactly: the order in
which networkx sees the nodes is used to break ties. The two writers below reproduce the
committed files byte for byte (Newman/Arenas networks: edges sorted; SNAP networks: networkx
edge order).

Usage:
    python data/prepare_graphs.py [--raw-dir data/raw] [--out-dir data/graphs] [--only jazz,ca_grqc]
"""

from __future__ import annotations

import argparse
import gzip
import io
import random
import re
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
NEWMAN = "https://websites.umich.edu/~mejn/netdata/"
ARENAS = "https://deim.urv.cat/~alexandre.arenas/data/xarxes/"
SNAP = "https://snap.stanford.edu/data/"

# name -> (archive url, member inside the zip (None for .gz), format)
SOURCES = {
    "dolphins": (NEWMAN + "dolphins.zip", "dolphins.gml", "gml"),
    "polbooks": (NEWMAN + "polbooks.zip", "polbooks.gml", "gml"),
    "adjnoun": (NEWMAN + "adjnoun.zip", "adjnoun.gml", "gml"),
    "football": (NEWMAN + "football.zip", "football.gml", "gml"),
    "celegans_neural": (NEWMAN + "celegansneural.zip", "celegansneural.gml", "gml"),
    "jazz": (ARENAS + "jazz.zip", "jazz.net", "pajek"),
    "celegans_metabolic": (ARENAS + "celegans_metabolic.zip", "celegans_metabolic.net", "pajek"),
    "email_urv": (ARENAS + "email.zip", "email.txt", "edgelist"),
    "email_eu_core": (SNAP + "email-Eu-core.txt.gz", None, "snap"),
    "ca_grqc": (SNAP + "ca-GrQc.txt.gz", None, "snap"),
}


def parse_gml(text: str) -> nx.Graph:
    # regex parser: some of these .gml files have duplicate edges that nx.read_gml rejects
    G = nx.Graph()
    G.add_nodes_from(int(x) for x in re.findall(r"node\s*\[\s*id\s+(\d+)", text))
    G.add_edges_from((int(a), int(b)) for a, b in re.findall(r"source\s+(\d+)\s+target\s+(\d+)", text))
    return G


def parse_pajek(text: str) -> nx.Graph:
    G, sec = nx.Graph(), None
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0].startswith("*"):
            sec = t[0].lower()
            continue
        if sec in ("*arcs", "*edges") and len(t) >= 2:
            G.add_edge(int(t[0]), int(t[1]))
    return G


def parse_edgelist(text: str) -> nx.Graph:
    G = nx.Graph()
    for line in text.splitlines():
        t = line.split()
        if len(t) >= 2 and not line.startswith(("#", "%")):
            G.add_edge(int(t[0]), int(t[1]))
    return G


def parse_snap(text: str) -> nx.Graph:
    G = nx.Graph()
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        u, v = map(int, line.split()[:2])
        if u != v:  # self-loops skipped before insertion (this fixes the node order)
            G.add_edge(u, v)
    return G


PARSERS = {"gml": parse_gml, "pajek": parse_pajek, "edgelist": parse_edgelist, "snap": parse_snap}


def fetch(url: str, raw_dir: Path) -> bytes:
    path = raw_dir / url.rsplit("/", 1)[1]
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_bytes()


def load_raw(name: str, raw_dir: Path) -> nx.Graph:
    url, member, fmt = SOURCES[name]
    data = fetch(url, raw_dir)
    if member is None:
        text = gzip.decompress(data).decode(errors="ignore")
    else:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            text = z.read(member).decode(errors="ignore")
    return PARSERS[fmt](text)


def edge_lines(name: str, G0: nx.Graph) -> tuple[list[str], nx.Graph]:
    G0 = nx.Graph(G0)
    G0.remove_edges_from(list(nx.selfloop_edges(G0)))
    L = max(nx.connected_components(G0), key=len)
    G = nx.convert_node_labels_to_integers(G0.subgraph(L).copy(), ordering="sorted")
    if SOURCES[name][2] == "snap":
        lines = [f"{u} {v}" for u, v in G.edges()]
    else:
        lines = [f"{min(u, v)} {max(u, v)}" for u, v in sorted(G.edges())]
    return lines, G


def queries(G: nx.Graph) -> list[int]:
    nodes = sorted(G.nodes())
    return nodes if len(nodes) <= 120 else random.Random(0).sample(nodes, 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(HERE / "raw"), help="where downloaded archives are kept")
    ap.add_argument("--out-dir", default=str(HERE / "graphs"))
    ap.add_argument("--only", default=None, help="comma-separated subset of graph names")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (a.only.split(",") if a.only else SOURCES):
        G0 = load_raw(name, Path(a.raw_dir))
        lines, G = edge_lines(name, G0)
        (out / f"{name}_lcc.txt").write_text("".join(l + "\n" for l in lines))
        (out / f"{name}_queries.txt").write_text(",".join(map(str, queries(G))))
        print(f"{name:20s} raw {G0.number_of_nodes():5d} nodes -> LCC {G.number_of_nodes():5d} nodes, "
              f"{G.number_of_edges():6d} edges, {len(queries(G))} queries")


if __name__ == "__main__":
    main()
