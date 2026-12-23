"""Section "International embedding" (and the open-access angle).

Over the distinct bioinformatics works of the catalogue found in OpenAlex: share with a
foreign co-author per year, partner countries, field-normalised impact of international vs
domestic-only works, open-access status per year, and per member the balance of Turkish
and foreign outside co-authors. Since the BIB revision (editor's comment 7) also each member's own
international vs domestic works (``within_member``); all wording stays descriptive, not causal.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from . import network
from .dataset import Data, bio_works, plausible_year
from .indicators import work_countries
from .topics import community_works


WITHIN_MIN_EACH = 2          # works of each kind a member needs for the within-member comparison
WITHIN_BOOT = 2000
WITHIN_SEED = 20261203


def member_work_rows(data: Data) -> pd.DataFrame:
    """One row per (member, bioinformatics work with an OpenAlex record and known countries)."""
    from .openalex import work_key

    oa = data.oa_works()
    rows = []
    for rec in data.catalogue:
        seen = set()
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            key = work_key((work.get("ids") or {}).get("openalex"))
            if not key or key in seen or key not in oa:
                continue
            seen.add(key)
            w = oa[key]
            countries = work_countries(w)
            if not countries:
                continue
            pct = w.get("citation_normalized_percentile") or {}
            rows.append({"member": rec["yok_id"], "international": int(bool(countries - {"TR"})),
                         "fwci": w.get("fwci"), "top10": pct.get("is_in_top_10_percent")})
    return pd.DataFrame(rows, columns=["member", "international", "fwci", "top10"])


def within_member(df: pd.DataFrame, min_each: int = WITHIN_MIN_EACH, n_boot: int = WITHIN_BOOT,
                  seed: int = WITHIN_SEED) -> Dict[str, Any]:
    """Each member's own international vs domestic works (editor's comment 7).

    For members with at least ``min_each`` works of each kind and an FWCI on them: the member's mean
    log(1 + FWCI) of international works minus that of domestic works; the median difference, the share
    of members with a positive difference and a Wilcoxon signed-rank test; and the within-member
    (member fixed-effects) difference over all their works with a member-bootstrap 95% interval.
    Descriptive only: it holds the member constant but not the topic, team size or venue of each work.
    """
    from scipy.stats import wilcoxon

    f = df.dropna(subset=["fwci"]).copy()
    f["y"] = np.log1p(f["fwci"].astype(float))
    counts = f.groupby(["member", "international"]).size().unstack(fill_value=0)
    for col in (0, 1):
        if col not in counts:
            counts[col] = 0
    keep = counts[(counts[0] >= min_each) & (counts[1] >= min_each)].index
    f = f[f["member"].isin(keep)]
    out: Dict[str, Any] = {"min_works_each": min_each, "members": int(len(keep)),
                           "members_with_any_both": int(((counts[0] >= 1) & (counts[1] >= 1)).sum()),
                           "works": int(len(f))}
    if len(keep) < 3:
        return out
    means = f.groupby(["member", "international"])["y"].mean().unstack()
    diff = (means[1] - means[0]).to_numpy()
    out.update({
        "median_diff_log1p_fwci": round(float(np.median(diff)), 3),
        "mean_diff_log1p_fwci": round(float(np.mean(diff)), 3),
        "members_international_higher_pct": round(100 * float(np.mean(diff > 0)), 1),
        "wilcoxon_p": round(float(wilcoxon(diff).pvalue), 6) if np.any(diff != 0) else None,
    })

    # Member fixed effects: demean within member; the slope is sum(Sxy) / sum(Sxx) over members, so
    # resampling members only needs the per-member sums.
    f["xd"] = f["international"] - f.groupby("member")["international"].transform("mean")
    f["yd"] = f["y"] - f.groupby("member")["y"].transform("mean")
    f["sxy"], f["sxx"] = f["xd"] * f["yd"], f["xd"] * f["xd"]
    sums = f.groupby("member")[["sxy", "sxx"]].sum()
    sxy, sxx = sums["sxy"].to_numpy(), sums["sxx"].to_numpy()
    beta = float(sxy.sum() / sxx.sum())
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sxy), size=(n_boot, len(sxy)))
    boots = sxy[pick].sum(axis=1) / sxx[pick].sum(axis=1)
    out.update({"fixed_effects_diff_log1p_fwci": round(beta, 3),
                "fixed_effects_ci95": [round(float(np.percentile(boots, 2.5)), 3),
                                       round(float(np.percentile(boots, 97.5)), 3)],
                "bootstrap": n_boot})
    t = df.dropna(subset=["top10"]).copy()
    t = t[t["member"].isin(keep)]
    if len(t):
        t["top10"] = t["top10"].astype(float)
        # Step 171: both columns even when one kind has no top-10% flag, and no comparison without a member
        # who has both (a missing column raised a KeyError, an empty frame gave NaN).
        share = t.groupby(["member", "international"])["top10"].mean().unstack().reindex(columns=[0, 1])
        share = share.dropna()
        if len(share):
            out["top10_share_pct_within"] = {"international": round(100 * float(share[1].mean()), 1),
                                             "domestic": round(100 * float(share[0].mean()), 1)}
    return out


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
              "top10_share_international_pct": round(100 * float(t10.loc[t10["international"] == 1, "top10"].mean()), 2)
              if (t10["international"] == 1).any() else None,
              "top10_share_domestic_pct": round(100 * float(t10.loc[t10["international"] == 0, "top10"].mean()), 2)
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
               "members_mostly_foreign_outside_pct": round(100 * float(np.mean([r > 0.5 for r in ratio])), 1) if ratio else None,
               "within_member": within_member(member_work_rows(data))}
    (out / "international.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
