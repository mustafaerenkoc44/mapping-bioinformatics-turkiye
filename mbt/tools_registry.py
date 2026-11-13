"""Supplementary table: software tools and databases published by the community.

Step 1 (automatic): candidate works whose title announces a resource ("Name: a web server
for ...", "database", "R package", ...), among the catalogue's distinct bioinformatics works.
Step 2 (curated): ``mbt/reference/tools_curated.csv`` records, per DOI or OpenAlex id, whether
the work presents a tool or database built with a Turkish affiliation, its name and type.
The published table joins both; publications are public metadata (title, year, venue, DOI).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .dataset import Data
from .indicators import work_countries
from .topics import community_works

CURATED = Path(__file__).resolve().parent / "reference" / "tools_curated.csv"
RESOURCE = re.compile(r"\b(database|data ?base|web[- ]?server|webserver|web tool|web-based|toolkit|tool|software|"
                      r"package|pipeline|platform|server|resource|atlas|portal|repository|browser|library|"
                      r"framework|app|application)\b", re.I)
NAMED = re.compile(r"^\s*[A-Za-z0-9][\w.+-]{1,30}\s*[:–—-]\s+\S")


def candidates(data: Data) -> pd.DataFrame:
    rows = []
    for key, w in community_works(data).items():
        title = (w.get("title") or "").strip()
        named, resource = bool(NAMED.match(title)), bool(RESOURCE.search(title))
        if not (resource or named):
            continue
        source = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        rows.append({"openalex": key, "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                     "year": w.get("publication_year"), "title": title, "venue": source,
                     "named_title": int(named), "resource_word": int(resource),
                     "turkish_affiliation": int("TR" in work_countries(w)),
                     "citations": int(w.get("cited_by_count") or 0)})
    return pd.DataFrame(rows).sort_values(["named_title", "citations"], ascending=False) if rows else pd.DataFrame()


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    cand = candidates(data)
    cand.to_csv(out / "candidates.csv", index=False)
    summary: Dict[str, Any] = {"candidates": len(cand)}
    if CURATED.exists() and len(cand):
        with CURATED.open(encoding="utf-8") as fh:
            cur = pd.DataFrame(list(csv.DictReader(fh)))
        table = cand.merge(cur, on="openalex", how="inner")
        table = table[table["keep"] == "1"]
        table[["name", "type", "year", "title", "venue", "doi", "citations"]].sort_values(
            ["type", "year"]).to_csv(out / "tools_table.csv", index=False)
        summary.update({"curated": len(cur), "tools_and_databases": len(table),
                        "by_type": table["type"].value_counts().to_dict()})
    (out / "tools.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
