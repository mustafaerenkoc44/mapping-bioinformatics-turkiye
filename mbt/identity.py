"""Validation of the YOK <-> OpenAlex identity resolution.

For each catalogue member the portal merges the YOK publication list with the works of the
matched OpenAlex author; a work found on both sides is marked ``both``. If the match were
wrong, the two lists would describe different people and almost no YOK work would also be
attributed to the OpenAlex author. The share of a member's YOK-listed scholarly works that
OpenAlex also attributes to the matched author is therefore an objective identity signal.

Reported: match routes, members without an OpenAlex author, the distribution of this
overlap, and how many members with at least ``MIN_YOK_WORKS`` YOK works have an overlap
below ``LOW_OVERLAP`` (candidates for manual review; counts only).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .dataset import Data

SCHOLARLY_TYPES = {"article", "review", "preprint", "proceedings", "proceedings-article", "conference-paper"}
MIN_YOK_WORKS = 5
LOW_OVERLAP = 0.2


def overlap(rec: Dict[str, Any]) -> Dict[str, Any]:
    src = Counter(str(w.get("source") or "") for w in rec.get("works") or []
                  if (w.get("type") or "") in SCHOLARLY_TYPES)
    yok_side = src.get("both", 0) + src.get("yok", 0)
    return {"both": src.get("both", 0), "yok_only": src.get("yok", 0), "openalex_only": src.get("openalex", 0),
            "yok_side": yok_side, "overlap": (src.get("both", 0) / yok_side) if yok_side else np.nan}


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in data.catalogue:
        ids = rec.get("ids") or {}
        row = {"has_openalex": bool(ids.get("openalex_author_key") or ids.get("openalex_id")),
               "has_orcid": bool(ids.get("orcid")),
               "method": ((rec.get("match") or {}).get("method")) or "none"}
        row.update(overlap(rec))
        rows.append(row)
    df = pd.DataFrame(rows)
    eligible = df[df["has_openalex"] & (df["yok_side"] >= MIN_YOK_WORKS)]
    bins = pd.cut(eligible["overlap"], [-0.001, 0.2, 0.4, 0.6, 0.8, 1.0],
                  labels=["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"])
    bins.value_counts().sort_index().rename_axis("overlap").reset_index(name="members").to_csv(
        out / "overlap_distribution.csv", index=False)
    summary = {
        "members": len(df),
        "with_openalex_author": int(df["has_openalex"].sum()),
        "with_orcid": int(df["has_orcid"].sum()),
        "match_methods": dict(Counter(df["method"])),
        "members_with_min_yok_works": len(eligible),
        "median_overlap": round(float(eligible["overlap"].median()), 3) if len(eligible) else None,
        "overlap_at_least_half_pct": round(100 * float((eligible["overlap"] >= 0.5).mean()), 1) if len(eligible) else None,
        "low_overlap_members": int((eligible["overlap"] < LOW_OVERLAP).sum()),
        "thresholds": {"min_yok_works": MIN_YOK_WORKS, "low_overlap": LOW_OVERLAP},
    }
    table, summary["matched_vs_unmatched"] = matched_vs_unmatched(data, df["has_openalex"].tolist())
    table.to_csv(out / "matched_vs_unmatched.csv", index=False)
    (out / "identity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


COMPARE = ("rank", "culture", "uni_type", "region")


def matched_vs_unmatched(data: Data, matched) -> "tuple[pd.DataFrame, Dict[str, Any]]":
    """Selection check: members with and without a confirmed OpenAlex author, by group (counts)."""
    from scipy.stats import mannwhitneyu

    people = data.people().set_index("yok_id")
    df = people.loc[[r["yok_id"] for r in data.catalogue]].copy()
    df["group"] = ["matched" if m else "unmatched" for m in matched]
    rows = []
    for attr in COMPARE:
        for group, g in df.groupby("group"):
            for value, n in g[attr].replace("", "unknown").fillna("unknown").value_counts().items():
                rows.append({"attribute": attr, "group": group, "value": value, "n": int(n),
                             "pct": round(100 * n / len(g), 1)})
    a = df.loc[df["group"] == "matched", "total_score"]
    b = df.loc[df["group"] == "unmatched", "total_score"]
    summary: Dict[str, Any] = {
        "matched": int(len(a)), "unmatched": int(len(b)),
        "median_score_matched": float(a.median()) if len(a) else None,
        "median_score_unmatched": float(b.median()) if len(b) else None,
        "score_mannwhitney_p": round(float(mannwhitneyu(a, b).pvalue), 4) if len(a) and len(b) else None}
    for key, attr, value in (("professor", "rank", "Professor"), ("computational", "culture", "Computational"),
                             ("state", "uni_type", "state")):
        for group in ("matched", "unmatched"):
            g = df[df["group"] == group]
            summary[f"{key}_{group}_pct"] = round(100 * float((g[attr] == value).mean()), 1) if len(g) else None
    return pd.DataFrame(rows), summary
