"""Section "Does network position predict impact?".

Member-level regressions (robust HC1 errors): log(1 + mean FWCI of bioinformatics works)
and top-10% share on degree, betweenness (standardised) and membership of the largest
component, controlling for career years, rank, university type, department culture and
the international co-authorship share; logit for the portal's rising-star flag. These are
associations, not causal effects.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data
from .indicators import person_indicators

CONTROLS = "career_years + C(rank) + C(uni_type) + C(culture) + international_share"
TERMS = ("log_degree", "betweenness_z", "in_lcc")


def member_frame(data: Data) -> pd.DataFrame:
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    bc = nx.betweenness_centrality(core)
    lcc = max(nx.connected_components(core), key=len)
    people = data.people().set_index("yok_id")
    ind = person_indicators(data).set_index("yok_id")
    df = people.loc[[r["yok_id"] for r in data.catalogue]].join(ind, rsuffix="_ind")
    df["log_degree"] = np.log1p([core.degree(v) for v in df.index])
    b = np.array([bc[v] for v in df.index])
    df["betweenness_z"] = (b - b.mean()) / (b.std() or 1.0)
    df["in_lcc"] = [int(v in lcc) for v in df.index]
    return df


def tidy(fit, model: str) -> pd.DataFrame:
    ci = fit.conf_int()
    rows = [{"model": model, "term": t, "coef": round(float(fit.params[t]), 4),
             "ci_low": round(float(ci.loc[t, 0]), 4), "ci_high": round(float(ci.loc[t, 1]), 4),
             "p": round(float(fit.pvalues[t]), 4), "n": int(fit.nobs)} for t in TERMS if t in fit.params]
    return pd.DataFrame(rows)


def run(data: Data, out: Path) -> Dict[str, Any]:
    import statsmodels.formula.api as smf

    out.mkdir(parents=True, exist_ok=True)
    df = member_frame(data)
    rhs = " + ".join(TERMS) + " + " + CONTROLS
    tables, summary = [], {}
    for name, formula, kind in (("log_mean_fwci", f"log_mean_fwci ~ {rhs}", "ols"),
                                ("top10_share", f"top10_share ~ {rhs}", "ols"),
                                ("rising_star", f"rising_star ~ {rhs}", "logit")):
        sub = df.dropna(subset=["log_mean_fwci", "top10_share", "career_years", "international_share"])
        if kind == "logit" and sub["rising_star"].nunique() < 2:
            continue
        if kind == "logit":
            # Few rising stars: the full control set is singular, so keep career years only.
            formula = f"rising_star ~ {' + '.join(TERMS)} + career_years"
        try:
            fit = (smf.ols(formula, data=sub).fit(cov_type="HC1") if kind == "ols"
                   else smf.logit(formula, data=sub).fit(disp=0, cov_type="HC1", maxiter=200))
        except Exception as exc:  # noqa: BLE001 -- report, do not hide
            summary[name] = {"error": type(exc).__name__}
            continue
        t = tidy(fit, name)
        tables.append(t)
        summary[name] = {r.term: [r.coef, r.ci_low, r.ci_high, r.p] for r in t.itertuples()}
        summary[name]["n"] = int(fit.nobs)
    if tables:
        pd.concat(tables).to_csv(out / "models.csv", index=False)
    summary["rising_star_detail"] = rising_star_detail(df)
    position_groups(df).to_csv(out / "position_groups.csv", index=False)
    (out / "impact.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def rising_star_detail(df: pd.DataFrame) -> Dict[str, Any]:
    """Rising stars against network position, reported without the separated term.

    When every rising star sits in the largest component, the logit coefficient of ``in_lcc``
    diverges (complete separation). The component is then described by counts and Fisher's
    exact test, and the logit keeps degree, betweenness and career years only.
    """
    import statsmodels.formula.api as smf
    from scipy.stats import fisher_exact

    sub = df.dropna(subset=["career_years"])
    rising, lcc = sub["rising_star"].astype(int), sub["in_lcc"].astype(int)
    table = [[int(((rising == 1) & (lcc == 1)).sum()), int(((rising == 1) & (lcc == 0)).sum())],
             [int(((rising == 0) & (lcc == 1)).sum()), int(((rising == 0) & (lcc == 0)).sum())]]
    out: Dict[str, Any] = {"rising_stars": int(rising.sum()), "rising_in_lcc": table[0][0],
                           "others": int((rising == 0).sum()), "others_in_lcc": table[1][0],
                           "fisher_p": round(float(fisher_exact(table)[1]), 4), "n": int(len(sub))}
    if rising.nunique() == 2:
        try:
            fit = smf.logit("rising_star ~ log_degree + betweenness_z + career_years", data=sub).fit(
                disp=0, cov_type="HC1", maxiter=200)
            for t in ("log_degree", "betweenness_z"):
                out[t] = [round(float(fit.params[t]), 3), round(float(fit.pvalues[t]), 4)]
        except Exception as exc:  # noqa: BLE001 -- report, do not hide
            out["logit_error"] = type(exc).__name__
    return out


DEGREE_BINS = ((0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 10**6, "6+"))
MIN_GROUP = 3   # smaller groups are not shown, so no individual can be read off the table


def position_groups(df: pd.DataFrame) -> pd.DataFrame:
    """FWCI by co-author degree group and largest-component membership (aggregates only)."""
    degree = np.rint(np.expm1(df["log_degree"])).astype(int)
    group = pd.Series("", index=df.index)
    for low, high, name in DEGREE_BINS:
        group[(degree >= low) & (degree <= high)] = name
    rows = []
    for low, high, name in DEGREE_BINS:
        for in_lcc in (0, 1):
            g = df[(group == name) & (df["in_lcc"] == in_lcc)]
            f = g["mean_fwci"].dropna()
            if len(f) < MIN_GROUP:
                continue
            rows.append({"degree_group": name, "in_lcc": in_lcc, "members": int(len(f)),
                         "median_fwci": round(float(f.median()), 3),
                         "q1_fwci": round(float(f.quantile(0.25)), 3),
                         "q3_fwci": round(float(f.quantile(0.75)), 3),
                         "median_top10_pct": round(100 * float(g["top10_share"].dropna().median()), 1)})
    return pd.DataFrame(rows, columns=["degree_group", "in_lcc", "members", "median_fwci", "q1_fwci",
                                       "q3_fwci", "median_top10_pct"])
