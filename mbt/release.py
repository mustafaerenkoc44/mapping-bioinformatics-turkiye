"""De-identified data release (for Zenodo at submission).

Writes, for one snapshot, the core co-publication edge list (the file names keep 'coauthorship_'
of version 1.0) with pseudonymous node ids and a
node table with a single coarse attribute (department culture: three groups). University,
city, region, rank and gender are left out on purpose: combined with the network structure
they could single out a person. Pseudonyms are HMAC-SHA256 of the YOK id with a secret salt
kept on the analysis server, so they cannot be recomputed from public ids.

    python -m mbt.release --snapshot ... --derived ... --openalex ... --salt secrets/pseudonym_salt \
        --out data/release

The release goes to ``data/release/<label>/`` (not the repository) and is published only
after the authors' review.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from . import dataset, network


def pseudonym(yok_id: str, salt: bytes) -> str:
    return "P" + hmac.new(salt, yok_id.encode("utf-8"), hashlib.sha256).hexdigest()[:12]


def build(data: dataset.Data, salt: bytes) -> Dict[str, pd.DataFrame]:
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    pid = {v: pseudonym(v, salt) for v in core}
    if len(set(pid.values())) != len(pid):
        raise ValueError("pseudonym_collision")
    nodes = pd.DataFrame([{"node": pid[v], "culture": core.nodes[v]["culture"]} for v in core]).sort_values("node")
    edges = pd.DataFrame([{"source": min(pid[a], pid[b]), "target": max(pid[a], pid[b]), "weight": d["weight"]}
                          for a, b, d in core.edges(data=True)]).sort_values(["source", "target"])
    return {"nodes": nodes, "edges": edges}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--snapshot", "--derived", "--openalex", "--salt", "--out"):
        ap.add_argument(name, required=True, type=Path)
    args = ap.parse_args(argv)
    salt = args.salt.expanduser().read_bytes().strip()
    if len(salt) < 32:
        raise SystemExit("salt too short")
    data = dataset.load(args.snapshot.expanduser(), args.derived.expanduser(), args.openalex.expanduser())
    tables = build(data, salt)
    out = args.out.expanduser() / data.label
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"coauthorship_{name}.csv", index=False)
    (out / "README.txt").write_text(
        "Co-publication network of the trbio.info catalogue, snapshot " + data.label + ": two members are linked\n"
        "when they co-authored at least one article or proceedings paper.\n"
        "Nodes: pseudonymous researchers (keyed HMAC; not reversible without the authors' secret).\n"
        "culture: Computational / Hybrid / Life sciences & medicine / Other (department of appointment).\n"
        "Edges: undirected; weight = number of co-authored articles and proceedings papers.\n",
        encoding="utf-8")
    print(json.dumps({"nodes": len(tables["nodes"]), "edges": len(tables["edges"]), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
