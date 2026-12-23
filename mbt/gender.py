"""Optional angle: gender differences by rank and in collaboration patterns.

Gender is inferred from the first given name with a three-labeller panel (the authors'
LLM assistant and two other LLMs, each labelling every distinct name independently as
female, male or unisex/uncertain). Only names on which all three agree are used; unisex,
uncertain and disputed names stay "unknown" and are excluded. The label file lives on the
analysis server (``data/labels/gender_first_names.csv``); results are aggregates only.

Besides the unadjusted Mann-Whitney comparisons, international co-authorship and impact are also
compared with the controls of the returnee model in ``mbt.training`` (rank, career length,
department culture; BIB revision, an annotator's comment).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional

import networkx as nx
import numpy as np
import pandas as pd

from . import classify, network
from .dataset import Data
from .indicators import person_indicators
from .institutions import fold


CONTROLS = "C(rank) + career_years + C(culture)"      # as in the returnee model (mbt.training)
ADJUSTED = ("international_share", "log_mean_fwci")


def adjusted_models(known: pd.DataFrame, min_n: int = 30) -> Dict[str, Dict[str, Any]]:
    """OLS of each indicator on being a woman with the returnee model's controls, HC1 errors.

    ``known``: members with a female/male label and the columns gender, rank, culture,
    career_years and the indicators. An indicator with fewer than ``min_n`` complete rows, or
    without both genders, is left out."""
    import statsmodels.formula.api as smf

    df = known.assign(female=(known["gender"] == "female").astype(int))
    models: Dict[str, Dict[str, Any]] = {}
    for col in ADJUSTED:
        sub = df.dropna(subset=[col, "career_years"])
        if len(sub) < min_n or sub["female"].nunique() < 2:
            continue
        fit = smf.ols(f"{col} ~ female + {CONTROLS}", data=sub).fit(cov_type="HC1")
        ci = fit.conf_int().loc["female"]
        models[col] = {"coef": round(float(fit.params["female"]), 4),
                       "ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
                       "p": round(float(fit.pvalues["female"]), 4), "n": int(fit.nobs)}
    return models


def load_labels(path: Path) -> Dict[str, str]:
    with path.open(encoding="utf-8") as fh:
        return {fold(r["first_name"]): r["label"] for r in csv.DictReader(fh)}


def gender_of(full_name: str, labels: Dict[str, str]) -> str:
    first = (full_name or "").split()[:1]
    label = labels.get(fold(first[0])) if first else None
    return {"F": "female", "M": "male"}.get(label or "", "unknown")


def run(data: Data, out: Path, labels_path: Optional[Path] = None) -> Dict[str, Any]:
    from scipy.stats import mannwhitneyu

    labels_path = labels_path or (data.openalex_dir.parents[2] / "labels" / "gender_first_names.csv"
                                  if data.openalex_dir else None)
    if not labels_path or not labels_path.exists():
        return {"skipped": "no label file"}
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(labels_path)
    people = data.people().set_index("yok_id")
    cat = people.loc[[r["yok_id"] for r in data.catalogue]].copy()
    names = {r["yok_id"]: (r.get("personal") or {}).get("full_name", "") for r in data.catalogue}
    cat["gender"] = [gender_of(names[v], labels) for v in cat.index]
    known = cat[cat["gender"] != "unknown"]

    by_rank = pd.crosstab(known["rank"], known["gender"]).reindex(
        [r for r in classify.RANK_ORDER if r in set(known["rank"])])
    by_rank["female_pct"] = (100 * by_rank.get("female", 0) / by_rank.sum(axis=1)).round(1)
    by_rank.to_csv(out / "by_rank.csv")
    by_culture = pd.crosstab(known["culture"], known["gender"])
    by_culture["female_pct"] = (100 * by_culture.get("female", 0) / by_culture.sum(axis=1)).round(1)
    by_culture.to_csv(out / "by_culture.csv")

    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    for v in core:
        core.nodes[v]["gender"] = cat.loc[v, "gender"]
    lcc = max(nx.connected_components(core), key=len)
    bc = nx.betweenness_centrality(core)
    ind = person_indicators(data).set_index("yok_id")
    known = known.join(ind[["international_share", "log_mean_fwci", "career_years"]])
    known["degree"] = [core.degree(v) for v in known.index]
    known["in_lcc"] = [int(v in lcc) for v in known.index]
    known["betweenness"] = [bc[v] for v in known.index]
    rows = []
    for col in ("degree", "in_lcc", "betweenness", "international_share", "log_mean_fwci"):
        f, m = known.loc[known["gender"] == "female", col].dropna(), known.loc[known["gender"] == "male", col].dropna()
        rows.append({"indicator": col, "female_mean": round(float(f.mean()), 4), "male_mean": round(float(m.mean()), 4),
                     "female_median": round(float(f.median()), 4), "male_median": round(float(m.median()), 4),
                     "mannwhitney_p": round(float(mannwhitneyu(f, m).pvalue), 4) if len(f) > 2 and len(m) > 2 else None})
    pd.DataFrame(rows).to_csv(out / "indicators.csv", index=False)

    sub = core.subgraph(known.index).copy()
    sub.remove_nodes_from([v for v in list(sub) if sub.degree(v) == 0])
    obs, exp = network.expected_same(sub, "gender")
    summary = {"classified_pct": round(100 * len(known) / len(cat), 1), "female_pct": round(
        100 * float((known["gender"] == "female").mean()), 1),
        "female_pct_by_rank": by_rank["female_pct"].to_dict(),
        "female_pct_by_culture": by_culture["female_pct"].to_dict(),
        "same_gender_ties_observed_pct": round(100 * obs, 1), "same_gender_ties_expected_pct": round(100 * exp, 1),
        "indicators": {r["indicator"]: [r["female_mean"], r["male_mean"], r["mannwhitney_p"]] for r in rows},
        "adjusted_models": adjusted_models(known)}
    (out / "gender.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ----------------------------------------------------------------------------- the three-labeller panel
LABELS = ("F", "M", "U")


def combine(labellers: Dict[str, Dict[str, str]]) -> "tuple[Dict[str, str], Dict[str, Any]]":
    """Unanimous labels (F or M given by every labeller, else U) and an aggregate summary.

    ``labellers``: name -> {first name: F/M/U}. Every labeller must label the same names."""
    names = sorted(labellers)
    keys = [set(v) for v in labellers.values()]
    if not names or any(k != keys[0] for k in keys):
        raise ValueError("labellers must label the same names")
    if any(v not in LABELS for lab in labellers.values() for v in lab.values()):
        raise ValueError("labels must be F, M or U")
    out = {}
    for first in sorted(keys[0]):
        votes = {labellers[n][first] for n in names}
        out[first] = votes.pop() if len(votes) == 1 and "U" not in votes else "U"
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same = sum(labellers[a][k] == labellers[b][k] for k in keys[0])
            pairs[f"{a}~{b}"] = round(100 * same / len(keys[0]), 1)
    summary = {"labellers": names, "names": len(keys[0]),
               "labels_by_labeller": {n: {c: sum(v == c for v in labellers[n].values()) for c in LABELS} for n in names},
               "pairwise_agreement_pct": pairs,
               "unanimous": {c: sum(v == c for v in out.values()) for c in ("F", "M")},
               "left_unknown": sum(v == "U" for v in out.values())}
    return out, summary


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Combine the first-name gender labellers (unanimous F/M, else U)")
    ap.add_argument("--labels", required=True, type=Path, help="folder of <labeller>.json: {\"labels\": {name: F/M/U}}")
    ap.add_argument("--out", required=True, type=Path, help="data/labels/gender_first_names.csv")
    ap.add_argument("--summary", required=True, type=Path, help="aggregate summary (JSON)")
    args = ap.parse_args(argv)
    labellers = {p.stem: json.loads(p.read_text(encoding="utf-8"))["labels"]
                 for p in sorted(args.labels.expanduser().glob("*.json"))}
    labels, summary = combine(labellers)
    with args.out.expanduser().open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["first_name", "label"])
        w.writerows(sorted(labels.items()))
    args.summary.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.summary.expanduser().write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("labellers", "names", "unanimous", "left_unknown")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
