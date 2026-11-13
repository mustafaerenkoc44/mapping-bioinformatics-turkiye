"""Section "International embedding" (and the open-access angle).

Over the distinct bioinformatics works of the catalogue found in OpenAlex: share with a
foreign co-author per year, partner countries, field-normalised impact of international vs
domestic-only works, open-access status per year, and per member the balance of Turkish
and foreign outside co-authors.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from . import network
from .dataset import Data, plausible_year
from .indicators import work_countries
from .topics import community_works


def run(data: Data, out: Path) -> Dict[str, Any]:
    from scipy.stats import mannwhitneyu

    out.mkdir(parents=True, exist_ok=True)
    works = community_works(data)
    rows, partners = [], Counter()
    for key, w in works.items():
        countries = work_countries(w)
        foreign = sorted(countries - {"TR"})
        partners.update(foreign)
        pct = w.get("citation_normalized_percentile") or {}
        rows.append({"year": plausible_year(w.get("publication_year"), data.ref_year),
                     "known": int(bool(countries)),
                     "international": int(bool(foreign)) if countries else np.nan, "n_countries": len(countries),
                     "fwci": w.get("fwci"), "top10": pct.get("is_in_top_10_percent"),
                     "oa_status": (w.get("open_access") or {}).get("oa_status") or "unknown",
                     "is_oa": int(bool((w.get("open_access") or {}).get("is_oa")))})
    df = pd.DataFrame(rows)
    by_year = df.dropna(subset=["year"]).groupby("year").agg(
        works=("is_oa", "size"), works_with_countries=("known", "sum"),
        international_pct=("international", "mean"), oa_pct=("is_oa", "mean")).reset_index()
    by_year[["international_pct", "oa_pct"]] = (100 * by_year[["international_pct", "oa_pct"]]).round(1)
    by_year.to_csv(out / "by_year.csv", index=False)
    n = len(df)
    known = int(df["known"].sum())
    pd.DataFrame([{"country": c, "works": k, "pct_of_works_with_countries": round(100 * k / known, 1)}
                  for c, k in partners.most_common()]
                 ).to_csv(out / "partner_countries.csv", index=False)
    oa = df["oa_status"].value_counts().rename_axis("oa_status").reset_index(name="works")
    oa["pct"] = (100 * oa["works"] / n).round(1)
    oa.to_csv(out / "open_access.csv", index=False)

    f = df.dropna(subset=["fwci"])
    intl, dom = f.loc[f["international"] == 1, "fwci"], f.loc[f["international"] == 0, "fwci"]  # unknown excluded
    t10 = df.dropna(subset=["top10"])
    impact = {"international_works": int(len(intl)), "domestic_works": int(len(dom)),
              "median_fwci_international": round(float(intl.median()), 3) if len(intl) else None,
              "median_fwci_domestic": round(float(dom.median()), 3) if len(dom) else None,
              "mean_log1p_fwci_international": round(float(np.log1p(intl).mean()), 3) if len(intl) else None,
              "mean_log1p_fwci_domestic": round(float(np.log1p(dom).mean()), 3) if len(dom) else None,
              "mannwhitney_p": round(float(mannwhitneyu(intl, dom).pvalue), 6) if len(intl) > 2 and len(dom) > 2 else None,
              "top10_share_international_pct": round(100 * float(t10.loc[t10["international"] == 1, "top10"].mean()), 1)
              if (t10["international"] == 1).any() else None,
              "top10_share_domestic_pct": round(100 * float(t10.loc[t10["international"] == 0, "top10"].mean()), 1)
              if (t10["international"] == 0).any() else None}

    members = network.work_members(data, data.oa_works())
    outside = {"tr": defaultdict(set), "foreign": defaultdict(set)}
    for entry in members.values():
        for author, kind in entry["external"].items():
            if kind in outside:
                for m in entry["members"]:
                    outside[kind][m].add(author)
    tr_out, foreign_out = outside["tr"], outside["foreign"]
    ratio = []
    for rec in data.catalogue:
        t, fo = len(tr_out.get(rec["yok_id"], ())), len(foreign_out.get(rec["yok_id"], ()))
        if t + fo:
            ratio.append(fo / (t + fo))
    recent = by_year[by_year["year"] >= data.ref_year - 5]
    summary = {"works": n, "works_with_countries": known,
               "international_pct": round(100 * float(df["international"].mean()), 1) if known else None,
               "international_pct_last5": round(float((recent["international_pct"] * recent["works_with_countries"]).sum()
                                                      / max(1, recent["works_with_countries"].sum())), 1),
               "partner_countries": len(partners), "top_partners": dict(partners.most_common(8)),
               "open_access_pct": round(100 * df["is_oa"].mean(), 1) if n else None,
               "impact": impact,
               "members_foreign_share_of_outside_coauthors_median": round(float(np.median(ratio)), 3) if ratio else None,
               "members_mostly_foreign_outside_pct": round(100 * float(np.mean([r > 0.5 for r in ratio])), 1) if ratio else None}
    (out / "international.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
