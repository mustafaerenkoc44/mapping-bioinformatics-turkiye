"""Section "Training origins and advisor-student networks".

- Doctorate origin: Turkiye vs abroad, and the country of foreign doctorates
  (``mbt/reference/foreign_phd_institutions.csv``, curated by the authors).
- Returnees (doctorate abroad) vs domestically trained members: international co-authorship,
  field-normalised impact and network position, with rank, career-age and department
  controls.
- Advisor-student genealogy from YOK supervised doctoral theses: a student is linked to an
  advisor only when the student's name matches a snapshot record AND the thesis is
  confirmed by that record's own doctorate (title similarity >= 0.6, or same university
  with the year within one year).
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import institutions, network
from .dataset import Data, phd_entry
from .indicators import person_indicators

FOREIGN = Path(__file__).resolve().parent / "reference" / "foreign_phd_institutions.csv"
DOCTORAL_LEVELS = ("DOKTORA", "BUTUNLESIK DOKTORA", "SANATTA YETERLIK")


def _clean_name(name: str) -> str:
    name = re.sub(r"\{.*?\}", " ", name or "")
    key = institutions.fold(name)
    return re.sub(r"^THE ", "", key)


def foreign_country(name: str) -> str:
    table = {}
    with FOREIGN.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            table[_clean_name(row["name"])] = row["country"]
    return table.get(_clean_name(name), "")


def title_similarity(a: str, b: str) -> float:
    a, b = institutions.fold(a), institutions.fold(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def advisor_links(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Confirmed (advisor yok_id, student yok_id) doctoral supervision links between records."""
    by_name = defaultdict(list)
    for rec in records:
        by_name[institutions.fold((rec.get("personal") or {}).get("full_name", ""))].append(rec)
    links = []
    for adv in records:
        for th in adv.get("supervised_theses") or []:
            if institutions.fold(th.get("level", "")) not in DOCTORAL_LEVELS:
                continue
            for stu in by_name.get(institutions.fold(th.get("student_name", "")), []):
                if stu["yok_id"] == adv["yok_id"]:
                    continue
                phd = phd_entry(stu) or {}
                sim = title_similarity(th.get("title", ""), phd.get("thesis_title", ""))
                same_uni = institutions.fold(th.get("university", "")) == institutions.fold(phd.get("university") or "")
                try:
                    year_ok = phd.get("end_year") and abs(int(th.get("year")) - int(phd["end_year"])) <= 1
                except (TypeError, ValueError):
                    year_ok = False
                if sim >= 0.6 or (same_uni and year_ok):
                    links.append({"advisor": adv["yok_id"], "student": stu["yok_id"],
                                  "year": th.get("year"), "evidence": "title" if sim >= 0.6 else "university+year"})
    return links


def genealogy(links: List[Dict[str, Any]], people: pd.DataFrame, catalogue: set) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    g = nx.DiGraph()
    for link in links:
        g.add_edge(link["advisor"], link["student"])
    rows = []
    for comp in nx.weakly_connected_components(g):
        sub = g.subgraph(comp)
        roots = [v for v in sub if sub.in_degree(v) == 0]
        depth = nx.dag_longest_path_length(sub) if nx.is_directed_acyclic_graph(sub) else None
        unis = {people.loc[v, "university"] for v in comp if v in people.index}
        root_cats = Counter(people.loc[r, "dept_category"] for r in roots if r in people.index)
        rows.append({"family_size": len(comp), "catalogue_members": len(comp & catalogue),
                     "generations": (depth + 1) if depth is not None else None, "roots": len(roots),
                     "universities": len(unis),
                     "root_department": root_cats.most_common(1)[0][0] if root_cats else ""})
    fams = pd.DataFrame(rows).sort_values("family_size", ascending=False) if rows else pd.DataFrame(
        columns=["family_size", "catalogue_members", "generations", "roots", "universities", "root_department"])
    in_cat = [l for l in links if l["advisor"] in catalogue and l["student"] in catalogue]
    summary = {"links": len(links), "links_within_catalogue": len(in_cat),
               "members_with_advisor_in_records": len({l["student"] for l in links} & catalogue),
               "families": len(fams), "largest_family": int(fams["family_size"].max()) if len(fams) else 0,
               "max_generations": int(fams["generations"].max()) if len(fams) and fams["generations"].notna().any() else 0,
               "evidence": dict(Counter(l["evidence"] for l in links))}
    return fams, summary


def compare_returnees(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Medians by group with Mann-Whitney p, plus OLS with rank/career/department controls."""
    from scipy.stats import mannwhitneyu
    import statsmodels.formula.api as smf

    rows = []
    for col in ("international_share", "log_mean_fwci", "top10_share", "degree", "betweenness", "in_lcc"):
        a = df.loc[df["returnee"] == 1, col].dropna()
        b = df.loc[df["returnee"] == 0, col].dropna()
        p = float(mannwhitneyu(a, b).pvalue) if len(a) > 2 and len(b) > 2 else np.nan
        rows.append({"indicator": col, "returnees_n": len(a), "returnees_median": round(float(a.median()), 4) if len(a) else None,
                     "returnees_mean": round(float(a.mean()), 4) if len(a) else None,
                     "domestic_n": len(b), "domestic_median": round(float(b.median()), 4) if len(b) else None,
                     "domestic_mean": round(float(b.mean()), 4) if len(b) else None, "mannwhitney_p": round(p, 4)})
    models = {}
    for col in ("international_share", "log_mean_fwci", "degree"):
        sub = df.dropna(subset=[col, "career_years"])
        if len(sub) < 30:
            continue
        fit = smf.ols(f"{col} ~ returnee + C(rank) + career_years + C(culture)", data=sub).fit(cov_type="HC1")
        ci = fit.conf_int().loc["returnee"]
        models[col] = {"coef": round(float(fit.params["returnee"]), 4), "ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
                       "p": round(float(fit.pvalues["returnee"]), 4), "n": int(fit.nobs)}
    return pd.DataFrame(rows), models


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    people = data.people().set_index("yok_id")
    cat_ids = {r["yok_id"] for r in data.catalogue}
    cat = people.loc[sorted(cat_ids)].copy()

    countries, unknown = Counter(), Counter()
    for yid in cat.index:
        if cat.loc[yid, "phd_in_turkiye"] is False or cat.loc[yid, "phd_in_turkiye"] == False:  # noqa: E712
            code = foreign_country(cat.loc[yid, "phd_university"] or "")
            countries[code or "Unknown"] += 1
            if not code:
                unknown[cat.loc[yid, "phd_university"]] += 1
    pd.DataFrame(countries.most_common(), columns=["country", "n"]).to_csv(out / "phd_countries.csv", index=False)
    tr_phd = Counter(cat.loc[cat["phd_in_turkiye"] == True, "phd_university"])  # noqa: E712
    pd.DataFrame(tr_phd.most_common(), columns=["university", "n"]).to_csv(out / "phd_universities_tr.csv", index=False)

    ind = person_indicators(data).set_index("yok_id")
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    bc = nx.betweenness_centrality(core)
    lcc = max(nx.connected_components(core), key=len)
    df = cat.join(ind[["international_share", "log_mean_fwci", "top10_share", "career_years"]])
    df["degree"] = [core.degree(v) for v in df.index]
    df["betweenness"] = [bc[v] for v in df.index]
    df["in_lcc"] = [int(v in lcc) for v in df.index]
    df = df[df["phd_in_turkiye"].notna()].copy()
    df["returnee"] = (df["phd_in_turkiye"] == False).astype(int)  # noqa: E712
    table, models = compare_returnees(df.reset_index())
    table.to_csv(out / "returnees.csv", index=False)

    links = advisor_links(data.records)
    fams, gsum = genealogy(links, people, cat_ids)
    fams.to_csv(out / "families.csv", index=False)

    abroad = int(sum(countries.values()))
    summary = {"phd_abroad": abroad, "phd_abroad_countries": dict(countries.most_common()),
               "phd_abroad_us_share_pct": round(100 * countries.get("US", 0) / abroad, 1) if abroad else 0.0,
               "unmapped_foreign_phd": len(unknown), "phd_domestic_universities": len(tr_phd),
               "returnee_models": models, "genealogy": gsum}
    (out / "training.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
