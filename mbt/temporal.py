"""Section "How the field changed over time".

Five-year windows of co-authorship among catalogue members (works published in the
window): active members, ties, density, largest-component share, clustering; cumulative
growth of the largest component; whether new ties go to already well-connected members
(degree in the previous cumulative network vs new ties in the next window, and the degree
percentile of the incumbents that new entrants attach to; 0.5 = no preference); and the
share of entrants per window at universities founded in 2006 or later.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data

SEED = 20261101


def windows(ref_year: int, width: int = 5, first: int = 2001) -> List[Tuple[int, int]]:
    out, start = [], first
    while start + width - 1 <= ref_year - 1:
        out.append((start, start + width - 1))
        start += width
    return out


def active_members(works: Dict[str, Dict[str, Any]], span: Tuple[int, int]) -> set:
    return {m for e in works.values() if e["year"] and span[0] <= e["year"] <= span[1] for m in e["members"]}


def first_year(works: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    first: Dict[str, int] = {}
    for e in works.values():
        if e["year"]:
            for m in e["members"]:
                first[m] = min(first.get(m, 9999), e["year"])
    return first


def run(data: Data, out: Path) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    out.mkdir(parents=True, exist_ok=True)
    works = network.work_members(data, data.oa_works())
    people = data.people().set_index("yok_id")
    first = first_year(works)
    rows, attach_rows = [], []
    spans = windows(data.ref_year)
    for i, span in enumerate(spans):
        g = network.build_graph(data, works, "core", years=span)
        active = active_members(works, span)
        sub = g.subgraph(active).copy()
        cum = network.build_graph(data, works, "core", years=(1900, span[1]))
        cum_active = cum.subgraph([v for v in cum if first.get(v, 9999) <= span[1]]).copy()
        lcc = max((len(c) for c in nx.connected_components(sub)), default=0)
        cum_lcc = max((len(c) for c in nx.connected_components(cum_active)), default=0)
        entrants = [v for v, y in first.items() if span[0] <= y <= span[1] and v in people.index]
        new_uni = [people.loc[v, "uni_founded"] for v in entrants]
        rows.append({"window": f"{span[0]}-{span[1]}", "active_members": len(active), "ties": sub.number_of_edges(),
                     "density": round(nx.density(sub), 4) if len(sub) > 1 else 0.0,
                     "mean_degree": round(2 * sub.number_of_edges() / len(sub), 2) if len(sub) else 0.0,
                     "lcc_share_pct": round(100 * lcc / len(sub), 1) if len(sub) else 0.0,
                     "clustering": round(nx.average_clustering(sub), 3) if len(sub) else 0.0,
                     "cumulative_members": cum_active.number_of_nodes(),
                     "cumulative_lcc_share_pct": round(100 * cum_lcc / max(1, cum_active.number_of_nodes()), 1),
                     "entrants": len(entrants),
                     "entrants_new_university_pct": round(100 * np.mean([y is not None and not pd.isna(y) and y >= 2006
                                                                         for y in new_uni]), 1) if new_uni else None})
        if i + 1 < len(spans):
            nxt = spans[i + 1]
            later = network.build_graph(data, works, "core", years=nxt)
            incumbents = list(cum_active)
            new_ties = {v: sum(1 for u in later.neighbors(v) if not cum.has_edge(u, v)) for v in incumbents}
            deg = [cum_active.degree(v) for v in incumbents]
            rho = spearmanr(deg, [new_ties[v] for v in incumbents]).statistic if len(incumbents) > 5 else np.nan
            pct = {}
            if incumbents:
                order = pd.Series({v: cum_active.degree(v) for v in incumbents}).rank(pct=True)
                pct = order.to_dict()
            chosen = [pct[u] for v, y in first.items() if nxt[0] <= y <= nxt[1]
                      for u in later.neighbors(v) if u in pct]
            attach_rows.append({"from": f"{span[0]}-{span[1]}", "to": f"{nxt[0]}-{nxt[1]}",
                                "incumbents": len(incumbents), "spearman_degree_vs_new_ties": round(float(rho), 3),
                                "entrant_ties_to_incumbents": len(chosen),
                                "mean_incumbent_degree_percentile": round(float(np.mean(chosen)), 3) if chosen else None})
    pd.DataFrame(rows).to_csv(out / "windows.csv", index=False)
    pd.DataFrame(attach_rows).to_csv(out / "attachment.csv", index=False)
    summary = {"windows": rows, "attachment": attach_rows}
    (out / "temporal.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary

