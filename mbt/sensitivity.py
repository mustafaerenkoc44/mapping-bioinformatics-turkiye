"""Sensitivity of the headline findings to the definition of "bioinformatician".

Variants are subsets of the catalogue (so every member keeps full OpenAlex data):
- higher minimum scores (250, 300, 400; the catalogue uses the portal's current minimum);
- the stricter rule under discussion with the portal's scientific lead: members whose YOK
  research areas / expertise keywords do not mention bioinformatics must have at least 10%
  bioinformatics articles among their articles (proceedings excluded).
For each variant: size, geographic concentration, department cultures, network
fragmentation and international co-authorship.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from . import network, stats
from .census import BIG_THREE
from .dataset import Data
from .indicators import work_countries
from .institutions import fold
from .topics import community_works

BIO_WORDS = ("BIYOINFORMATIK", "BIYOENFORMATIK", "BIOINFORMATICS")


def yok_mentions_bio(rec: Dict[str, Any]) -> bool:
    ra = rec.get("research_areas") or {}
    texts = list(ra.get("yok") or []) + list(ra.get("yok_expertise_keywords") or [])
    return any(w in fold(t) for t in texts for w in BIO_WORDS)


def article_ratio_pct(rec: Dict[str, Any], flags: List[Dict[str, Any]]) -> float:
    arts = [f for f in flags if f["kind"] == "article" and not f["excluded"]]
    return 100.0 * sum(f["bio"] for f in arts) / len(arts) if arts else 0.0


def with_members(data: Data, keep: set) -> Data:
    records = [dict(r, in_catalog=bool(r.get("in_catalog")) and r["yok_id"] in keep) for r in data.records]
    sub = replace(data, records=records)
    sub._people, sub._oa = None, data._oa
    return sub


def headline(data: Data) -> Dict[str, Any]:
    people = data.people()
    cat = people[people["in_catalog"]]
    n = len(cat)
    per_uni = cat.groupby("university").size()
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    comps = sorted((len(c) for c in nx.connected_components(core)), reverse=True)
    works = community_works(data)
    intl = [bool(work_countries(w) - {"TR"}) for w in works.values() if work_countries(w)]
    return {"members": n, "universities": int(per_uni.size),
            "gini_universities": round(stats.gini(per_uni.values), 3),
            "big_three_share_pct": round(100 * float(cat["city"].isin(BIG_THREE).mean()), 1),
            "computational_pct": round(100 * float((cat["culture"] == "Computational").mean()), 1),
            "life_science_pct": round(100 * float((cat["culture"] == "Life sciences & medicine").mean()), 1),
            "isolates_pct": round(100 * sum(1 for _, d in core.degree() if d == 0) / n, 1) if n else None,
            "components": len(comps), "lcc_share_pct": round(100 * comps[0] / n, 1) if n else None,
            "international_works_pct": round(100 * float(np.mean(intl)), 1) if intl else None}


def variants(data: Data) -> Dict[str, set]:
    people = data.people().set_index("yok_id")
    cat = [r for r in data.catalogue]
    out = {"baseline": {r["yok_id"] for r in cat}}
    for thr in (250, 300, 400):
        out[f"min_score_{thr}"] = {r["yok_id"] for r in cat if people.loc[r["yok_id"], "total_score"] >= thr}
    out["article_10pct_rule"] = {r["yok_id"] for r in cat
                                 if yok_mentions_bio(r) or article_ratio_pct(r, data.flags[r["yok_id"]]) >= 10.0}
    return out


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, keep in variants(data).items():
        rows.append({"variant": name, **headline(with_members(data, keep))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "variants.csv", index=False)
    summary = {r["variant"]: {k: v for k, v in r.items() if k != "variant"} for r in rows}
    (out / "sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
