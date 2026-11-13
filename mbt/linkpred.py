"""Link prediction: which pairs of members start collaborating?

Temporal validation without leakage. For a cutoff year T, features come only from works
published up to T; the positive class is pairs not linked by T that co-author a work after
T. Candidates are pairs of members who both published by T.

- Training: rolling origins T = 2011, 2014, 2017, each labelled by the next three years
  (stacked, so the models see more new ties than one split offers).
- Test: T = 2020, labels from 2021 to the reference year.

Features: common neighbours, Adamic-Adar, Jaccard, resource allocation, preferential
attachment, shortest-path length (capped), topic cosine similarity (OpenAlex primary
topics of bioinformatics works up to T), same university / city / region / department
culture. Each heuristic is scored alone. The learned models use a compact, less collinear
set (path length, Jaccard, log preferential attachment, topic similarity and the four
"same ..." indicators): an L2-regularised logistic regression (C = 0.1) and gradient
boosting with large leaves. Metrics: ROC-AUC, average precision, precision at k.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data, bio_works, plausible_year
from .openalex import work_key

SEED = 20261101
HEURISTICS = ("common_neighbours", "adamic_adar", "jaccard", "resource_allocation", "pref_attachment",
              "neg_path_length", "topic_cosine")
FEATURES = HEURISTICS + ("same_university", "same_city", "same_region", "same_culture")
MODEL_FEATURES = ("neg_path_length", "jaccard", "log_pref_attachment", "topic_cosine",
                  "same_university", "same_city", "same_region", "same_culture")
# The deployed trbio.info recommender can only compute features from the portal's own data
# (co-author network, LLM sub-field labels, university), so it gets its own small model,
# validated the same way and exported for the portal.
PORTAL_FEATURES = ("neg_path_length", "jaccard", "subfield_jaccard", "same_university")
TRAIN_CUTOFFS = (2011, 2014, 2017)
HORIZON = 3
TEST_CUTOFF = 2020


def topic_matrix(data: Data, cutoff: int) -> Dict[str, Counter]:
    oa = data.oa_works()
    out = {}
    for rec in data.catalogue:
        c = Counter()
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            year = plausible_year(work.get("year"), data.ref_year)
            w = oa.get(work_key((work.get("ids") or {}).get("openalex")))
            t = (((w or {}).get("primary_topic") or {}).get("id"))
            if year and year <= cutoff and t:
                c[t] += 1
        out[rec["yok_id"]] = c
    return out


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    return dot / (np.sqrt(sum(v * v for v in a.values())) * np.sqrt(sum(v * v for v in b.values())))


def split(data: Data, works: Dict[str, Dict[str, Any]], cutoff: int, until: int,
          labels: Optional[Dict[str, Set[str]]] = None) -> pd.DataFrame:
    past = network.build_graph(data, works, "core", years=(1900, cutoff))
    future = network.build_graph(data, works, "core", years=(cutoff + 1, until))
    active = sorted({m for e in works.values() if e["year"] and e["year"] <= cutoff for m in e["members"]})
    people = data.people().set_index("yok_id")
    topics = topic_matrix(data, cutoff)
    if labels is None:          # the snapshot's current labels (they also saw titles after the cutoff)
        labels = {r["yok_id"]: set(((r.get("research_areas") or {}).get("ollama_subfields_en")) or [])
                  for r in data.catalogue}
    labels = {m: labels.get(m, set()) for m in {r["yok_id"] for r in data.catalogue}}
    lengths = dict(nx.all_pairs_shortest_path_length(past, cutoff=6))
    rows = []
    for a, b in itertools.combinations(active, 2):
        if past.has_edge(a, b):
            continue
        na, nb = set(past[a]), set(past[b])
        common = na & nb
        union = na | nb
        rows.append({
            "a": a, "b": b,
            "label": int(future.has_edge(a, b)),
            "common_neighbours": len(common),
            "adamic_adar": sum(1 / np.log(past.degree(z)) for z in common if past.degree(z) > 1),
            "jaccard": len(common) / len(union) if union else 0.0,
            "resource_allocation": sum(1 / past.degree(z) for z in common if past.degree(z) > 0),
            "pref_attachment": past.degree(a) * past.degree(b),
            "neg_path_length": -lengths.get(a, {}).get(b, 7),
            "topic_cosine": cosine(topics[a], topics[b]),
            "subfield_jaccard": (len(labels[a] & labels[b]) / len(labels[a] | labels[b])) if labels[a] | labels[b] else 0.0,
            "same_university": int(people.loc[a, "university"] == people.loc[b, "university"]),
            "same_city": int(people.loc[a, "city"] == people.loc[b, "city"]),
            "same_region": int(people.loc[a, "region"] == people.loc[b, "region"]),
            "same_culture": int(people.loc[a, "culture"] == people.loc[b, "culture"]),
        })
    return pd.DataFrame(rows, columns=["a", "b", "label", *FEATURES, "subfield_jaccard"])


def precision_at(y: np.ndarray, score: np.ndarray, k: int) -> float:
    order = np.argsort(-score, kind="stable")[:k]
    return float(y[order].mean()) if len(order) else float("nan")


def evaluate(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train = train.assign(log_pref_attachment=np.log1p(train["pref_attachment"]))
    test = test.assign(log_pref_attachment=np.log1p(test["pref_attachment"]))
    y = test["label"].to_numpy()
    rows = []
    def record(name: str, score: np.ndarray) -> None:
        rows.append({"model": name, "roc_auc": round(roc_auc_score(y, score), 3),
                     "average_precision": round(average_precision_score(y, score), 4),
                     "precision_at_50": round(precision_at(y, score, 50), 3),
                     "precision_at_100": round(precision_at(y, score, 100), 3)})
    for h in HEURISTICS:
        record(h, test[h].to_numpy(dtype=float))
    x_train, y_train = train[list(MODEL_FEATURES)].to_numpy(dtype=float), train["label"].to_numpy()
    x_test = test[list(MODEL_FEATURES)].to_numpy(dtype=float)
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    logit.fit(x_train, y_train)
    record("logistic_regression", logit.predict_proba(x_test)[:, 1])
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, min_samples_leaf=200,
                                         max_depth=3, random_state=SEED)
    gbm.fit(x_train, y_train)
    record("gradient_boosting", gbm.predict_proba(x_test)[:, 1])
    rows.append({"model": "base_rate", "roc_auc": 0.5, "average_precision": round(float(y.mean()), 4),
                 "precision_at_50": round(float(y.mean()), 4), "precision_at_100": round(float(y.mean()), 4)})
    return pd.DataFrame(rows)


def portal_model(train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, Any]:
    """L2 logistic regression on PORTAL_FEATURES; exported as plain numbers for the portal."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    x = train[list(PORTAL_FEATURES)].to_numpy(dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit((x - mean) / scale, train["label"])
    xt = (test[list(PORTAL_FEATURES)].to_numpy(dtype=float) - mean) / scale
    score = model.decision_function(xt)
    y = test["label"].to_numpy()
    return {"features": list(PORTAL_FEATURES), "mean": [round(float(v), 6) for v in mean],
            "scale": [round(float(v), 6) for v in scale], "coef": [round(float(v), 6) for v in model.coef_[0]],
            "intercept": round(float(model.intercept_[0]), 6), "path_cap": 7,
            "train_cutoffs": list(TRAIN_CUTOFFS), "horizon_years": HORIZON, "test_cutoff": TEST_CUTOFF,
            "test_roc_auc": round(float(roc_auc_score(y, score)), 3),
            "test_average_precision": round(float(average_precision_score(y, score)), 4),
            "test_precision_at_50": round(precision_at(y, score, 50), 3),
            "test_base_rate": round(float(y.mean()), 4)}


def run(data: Data, out: Path, subfield_labels: Optional[Path] = None) -> Dict[str, Any]:
    """``subfield_labels``: a ``mbt.relabel`` output (labels from titles up to the test cutoff, so the
    sub-field feature does not see the test years); without it the snapshot's labels are used. A path
    containing ``{cutoff}`` names one file per cutoff, so every training split also uses only the
    titles published up to its own cutoff (no feature sees the years it predicts)."""
    out.mkdir(parents=True, exist_ok=True)
    labels = None
    per_cutoff = subfield_labels is not None and "{cutoff}" in str(subfield_labels)
    if subfield_labels:
        from .relabel import load_labels
        if per_cutoff:
            by = {t: load_labels(Path(str(subfield_labels).format(cutoff=t))) for t in (*TRAIN_CUTOFFS, TEST_CUTOFF)}
        else:
            labels = load_labels(Path(subfield_labels))
            by = {t: labels for t in (*TRAIN_CUTOFFS, TEST_CUTOFF)}
    else:
        by = {t: None for t in (*TRAIN_CUTOFFS, TEST_CUTOFF)}
    works = network.work_members(data, data.oa_works())
    train = pd.concat([split(data, works, t, t + HORIZON, by[t]) for t in TRAIN_CUTOFFS], ignore_index=True)
    test = split(data, works, TEST_CUTOFF, data.ref_year, by[TEST_CUTOFF])
    source = ("titles_up_to_each_cutoff" if per_cutoff else
              f"titles_up_to_{TEST_CUTOFF}" if labels is not None else "snapshot")
    summary: Dict[str, Any] = {"subfield_labels": source,
                               "train_pairs": len(train), "train_positives": int(train["label"].sum()),
                               "test_pairs": len(test), "test_positives": int(test["label"].sum())}
    if train["label"].sum() >= 5 and test["label"].sum() >= 5:
        table = evaluate(train, test)
        table.to_csv(out / "evaluation.csv", index=False)
        summary["evaluation"] = table.set_index("model").to_dict(orient="index")
        model = portal_model(train, test)
        (out / "portal_model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
        summary["portal_model"] = {k: model[k] for k in ("test_roc_auc", "test_average_precision",
                                                         "test_precision_at_50", "test_base_rate")}
    (out / "linkpred.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
