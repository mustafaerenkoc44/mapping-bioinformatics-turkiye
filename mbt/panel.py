"""Human panel results (BIB-26-2904 revision, editor's comments 1-3).

The labels come from the annotator panel on trbio.info (portal Step 363): either the admin page's
JSON export (``trbio-annotations/1``) or, on the server, the portal's MongoDB read-only (same shape).
An annotator counts in a task only after finishing at least ``MIN_SHARE`` of its items, so a handful
of trial labels never enters the agreement figures; every annotator's count is still reported.

Per task:

* ``bio``      yes/no per catalogue member: each annotator's yes share, pairwise Cohen kappa and Gwet AC1,
               Fleiss kappa (three or more annotators), the consensus (majority) precision of the catalogue
               and, given the three-LLM majority per member, agreement, kappa and AC1 with it;
* ``areas``    1-3 of the curated areas per member: pairwise Jaccard, per-area kappa (macro mean), and
               the portal's model labels against the panel consensus (areas chosen by a majority), against each
               annotator alone, and the share of the model's labels that any and that every annotator chose;
* ``identity`` correct/wrong/mixed per OpenAlex match: kappa, AC1, consensus shares, and the YOK-OpenAlex work
               overlap (``mbt.identity``) by consensus label;
* ``nonmatch`` one of seven reasons per YOK-only work: kappa and AC1 over works, the consensus distribution and,
               given model labels, each model's agreement with the human consensus.

In the snapshot of 2026-12-03 (tasks ``identity`` and ``nonmatch``): the first author labelled all 100 author matches and
all 844 works by hand; Codex only entered these labels into the portal from the first author's document.

Only counts, shares and coefficients are written; item ids and titles stay on the server, and the
annotators' portal accounts become A1, A2, ... (in the sorted order of the account names), so the
file can be committed. Each task also gives the mean over annotator pairs, which the manuscript uses.

Cohen's kappa collapses when nearly every item gets the same label (the catalogue task: two annotators who
agree on 95% of the members and say yes for 96-97% of them reach kappa 0.21; Feinstein and Cicchetti 1990), so
every nominal comparison also carries Gwet's AC1 (Gwet 2008), whose chance agreement does not grow with the
prevalence of one label.

    python -m mbt.panel --mongo mongodb://127.0.0.1:27017 --snapshot S --derived D --out results/<label>/panel
    python -m mbt.panel --export labels.json ...
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .validation import cohen_kappa

SCHEMA = "trbio-annotations/1"
MIN_SHARE = 0.5
BIO = ("yes", "no")
IDENTITY = ("correct", "wrong", "mixed")
NONMATCH = ("national_not_in_oa", "oa_other_author", "oa_author_missing", "type_not_covered",
            "yok_record_error", "title_mismatch_same", "other")
MAX_AREAS = 3


# ----------------------------------------------------------------------------- input
def read_mongo(db) -> Dict[str, Any]:
    """The portal's export shape, read-only from its database (annotation_tasks, annotations)."""
    tasks = [{"key": t["_id"], "items": t.get("items") or [], "snapshot": t.get("snapshot"),
              "population": t.get("population")} for t in db.annotation_tasks.find({})]
    labels = [{"task": r.get("task"), "item": r.get("item"), "annotator": r.get("annotator"),
               "value": r.get("value")} for r in db.annotations.find({})]
    return {"schema": SCHEMA, "tasks": tasks, "labels": labels}


def load_export(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    return data


def pseudonymise(export: Dict[str, Any]) -> Dict[str, Any]:
    """The export with every annotator account replaced by A1, A2, ... (sorted account names)."""
    names = sorted({str(r.get("annotator")) for r in export.get("labels") or []})
    alias = {n: f"A{i}" for i, n in enumerate(names, 1)}
    labels = [dict(r, annotator=alias[str(r.get("annotator"))]) for r in export.get("labels") or []]
    return dict(export, labels=labels)


def is_done(task: str, item: Dict[str, Any], value: Any) -> bool:
    if task == "nonmatch":
        return isinstance(value, dict) and all(value.get(w["wid"]) in NONMATCH for w in item.get("works") or [])
    if task == "areas":
        return isinstance(value, list) and 1 <= len(value) <= MAX_AREAS
    allowed = BIO if task == "bio" else IDENTITY
    return value in allowed


def task_labels(export: Dict[str, Any], task: str) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, int]]:
    """(item id -> item, annotator -> {item id: value} for active annotators, finished items per annotator).

    For ``nonmatch`` a partly labelled item still contributes its labelled works."""
    spec = next((t for t in export.get("tasks") or [] if t.get("key") == task), None)
    if spec is None:
        return {}, {}, {}
    items = {str(i["id"]): i for i in spec.get("items") or []}
    per: Dict[str, Dict[str, Any]] = {}
    done = Counter()
    for row in export.get("labels") or []:
        if row.get("task") != task or str(row.get("item")) not in items:
            continue
        item = items[str(row["item"])]
        if is_done(task, item, row.get("value")):
            done[row["annotator"]] += 1
        if task == "nonmatch" and isinstance(row.get("value"), dict):
            per.setdefault(row["annotator"], {})[str(row["item"])] = {
                w: r for w, r in row["value"].items() if r in NONMATCH}
        elif is_done(task, item, row.get("value")):
            per.setdefault(row["annotator"], {})[str(row["item"])] = row["value"]
    active = {a: v for a, v in per.items() if items and done[a] >= MIN_SHARE * len(items)}
    return items, active, dict(done)


# ----------------------------------------------------------------------------- statistics
def fleiss_kappa(rows: Sequence[Sequence[str]], categories: Sequence[str]) -> Optional[float]:
    """Fleiss' kappa over items that every rater labelled (each row: one label per rater)."""
    rows = [r for r in rows if r and all(x in categories for x in r)]
    if not rows:
        return None
    n = len(rows[0])
    if n < 2 or any(len(r) != n for r in rows):
        return None
    counts = [[r.count(c) for c in categories] for r in rows]
    p_item = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    p_bar = sum(p_item) / len(rows)
    p_cat = [sum(row[j] for row in counts) / (len(rows) * n) for j in range(len(categories))]
    pe = sum(p * p for p in p_cat)
    return round((p_bar - pe) / (1 - pe), 3) if pe < 1 else 1.0


def gwet_ac1(a: Sequence[Optional[str]], b: Sequence[Optional[str]], categories: Sequence[str]) -> Optional[float]:
    """Gwet's AC1 for two raters over the items both labelled (Gwet 2008, doi:10.1348/000711006X126600).

    Chance agreement is sum_k pi_k (1 - pi_k) / (K - 1), pi_k the mean share of category k over the two
    raters and K the number of categories of the scheme (not only those used)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    k = len(categories)
    if not pairs or k < 2:
        return None
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pi = [(sum(x == c for x, _ in pairs) + sum(y == c for _, y in pairs)) / (2 * n) for c in categories]
    pe = sum(p * (1 - p) for p in pi) / (k - 1)          # at most 1/K, so never 1
    return round((po - pe) / (1 - pe), 3)


def majority_label(labels: Iterable[Optional[str]]) -> Optional[str]:
    """The label more than half of the given labels agree on, else None."""
    votes = [l for l in labels if l is not None]
    if not votes:
        return None
    top, n = Counter(votes).most_common(1)[0]
    return top if n * 2 > len(votes) else None


def nominal(per: Dict[str, Dict[str, str]], categories: Sequence[str]) -> Dict[str, Any]:
    """Pairwise agreement, kappa and AC1, Fleiss kappa, consensus over items labelled by every annotator."""
    names = sorted(per)
    common = sorted(set.intersection(*(set(v) for v in per.values()))) if per else []
    pairs = {}
    for a, b in combinations(names, 2):
        shared = sorted(set(per[a]) & set(per[b]))
        x, y = [per[a][k] for k in shared], [per[b][k] for k in shared]
        pairs[f"{a}~{b}"] = {"items": len(shared),
                             "agreement_pct": round(100 * sum(i == j for i, j in zip(x, y)) / len(shared), 1)
                             if shared else None,
                             "kappa": cohen_kappa(x, y) if shared else None,
                             "ac1": gwet_ac1(x, y, categories) if shared else None}
    consensus = {k: majority_label(per[n][k] for n in names) for k in common}
    return {"annotators": len(names), "items_all_labelled": len(common), "pairwise": pairs,
            "mean_pairwise_agreement_pct": _mean(p["agreement_pct"] for p in pairs.values()),
            "mean_pairwise_kappa": _mean((p["kappa"] for p in pairs.values()), 3),
            "mean_pairwise_ac1": _mean((p["ac1"] for p in pairs.values()), 3),
            "decided": sum(v is not None for v in consensus.values()),
            "fleiss_kappa": fleiss_kappa([[per[n][k] for n in names] for k in common], categories)
            if len(names) >= 3 else None,
            "label_shares_pct": {n: _shares(per[n].values(), categories) for n in names},
            "consensus": consensus_counts(consensus, categories),
            "_consensus": consensus}


def consensus_counts(consensus: Dict[str, Optional[str]], categories: Sequence[str]) -> Dict[str, int]:
    """Items per consensus label, every category written with zeros (Step 168: a missing "wrong" key left
    \\PanelIdWrong undefined); "no_majority" counts the items without one."""
    if not consensus:
        return {}
    counts = Counter(v if v else "no_majority" for v in consensus.values())
    return {c: counts.get(c, 0) for c in list(categories) + ["no_majority"]} | dict(counts)


def _mean(values: Iterable[Optional[float]], digits: int = 1) -> Optional[float]:
    """Mean of the values that exist (over annotator pairs), else None."""
    xs = [v for v in values if v is not None]
    return round(sum(xs) / len(xs), digits) if xs else None


def _shares(values: Iterable[str], categories: Sequence[str]) -> Dict[str, float]:
    c = Counter(values)
    total = sum(c.values())
    return {k: round(100 * c[k] / total, 1) for k in categories} if total else {}


def _versus(consensus: Dict[str, Optional[str]], other: Dict[str, Optional[str]],
            categories: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Consensus against another labelling; with ``categories`` also Gwet's AC1."""
    keys = sorted(k for k in consensus if consensus[k] is not None and other.get(k) is not None)
    x, y = [consensus[k] for k in keys], [other[k] for k in keys]
    out = {"items": len(keys),
           "agreement_pct": round(100 * sum(i == j for i, j in zip(x, y)) / len(keys), 1) if keys else None,
           "kappa": cohen_kappa(x, y) if keys else None}
    if categories is not None:
        out["ac1"] = gwet_ac1(x, y, categories) if keys else None
    return out


def yes_share_bounds(consensus: Dict[str, Optional[str]]) -> Optional[Dict[str, float]]:
    """Share of yes over every item, with the items that have no majority counted all as no, then all as yes."""
    total = len(consensus)
    if not total:
        return None
    yes = sum(v == "yes" for v in consensus.values())
    split = sum(v is None for v in consensus.values())
    return {"split_as_no": round(100 * yes / total, 1), "split_as_yes": round(100 * (yes + split) / total, 1)}


def bio(export: Dict[str, Any], llm_majority: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    items, per, done = task_labels(export, "bio")
    out = {"items": len(items), "finished_by_annotator": done, **nominal(per, BIO)}
    cons = out.pop("_consensus")
    decided = [v for v in cons.values() if v]
    out["catalogue_precision_pct"] = round(100 * decided.count("yes") / len(decided), 1) if decided else None
    # The precision above leaves out the members the annotators split on; these two bounds keep them in.
    out["undecided"] = len(cons) - len(decided)
    out["catalogue_precision_bounds_pct"] = yes_share_bounds(cons)
    if llm_majority is not None:
        by_member = {str(items[k].get("yok_id")): v for k, v in cons.items()}
        out["vs_llm_majority"] = _versus(by_member, llm_majority, BIO)
    return out


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def micro_prf(pairs: Iterable[Tuple[Set[str], Set[str]]]) -> Dict[str, float]:
    """Micro precision, recall and F1 over (model labels, reference labels) per item."""
    tp = fp = fn = 0
    for m, ref in pairs:
        tp, fp, fn = tp + len(m & ref), fp + len(m - ref), fn + len(ref - m)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def areas(export: Dict[str, Any], model: Optional[Dict[str, Sequence[str]]] = None) -> Dict[str, Any]:
    items, per, done = task_labels(export, "areas")
    names = sorted(per)
    common = sorted(set.intersection(*(set(v) for v in per.values()))) if per else []
    out: Dict[str, Any] = {"items": len(items), "finished_by_annotator": done, "annotators": len(names),
                           "items_all_labelled": len(common), "pairwise": {}}
    for a, b in combinations(names, 2):
        shared = sorted(set(per[a]) & set(per[b]))
        js = [jaccard(set(per[a][k]), set(per[b][k])) for k in shared]
        used = sorted({x for k in shared for x in list(per[a][k]) + list(per[b][k])})
        kappas = [cohen_kappa(["1" if x in per[a][k] else "0" for k in shared],
                              ["1" if x in per[b][k] else "0" for k in shared]) for x in used]
        kappas = [k for k in kappas if k is not None]
        out["pairwise"][f"{a}~{b}"] = {"items": len(shared),
                                      "mean_jaccard": round(sum(js) / len(js), 3) if js else None,
                                      "macro_area_kappa": round(sum(kappas) / len(kappas), 3) if kappas else None}
    pairs = out["pairwise"].values()
    out["mean_pairwise_jaccard"] = _mean((p["mean_jaccard"] for p in pairs), 3)
    out["mean_pairwise_area_kappa"] = _mean((p["macro_area_kappa"] for p in pairs), 3)
    consensus = {k: {x for x in {y for n in names for y in per[n][k]}       # chosen by a majority (both of two)
                     if sum(x in per[n][k] for n in names) * 2 > len(names)} for k in common}
    if len(names) > 1 and common:
        chosen = [[set(per[n][k]) for n in names] for k in common]
        out["same_areas_items"] = sum(all(c == cs[0] for c in cs) for cs in chosen)
        out["common_area_items"] = sum(bool(set.intersection(*cs)) for cs in chosen)
    out["consensus_areas_per_member"] = (round(sum(len(v) for v in consensus.values()) / len(consensus), 2)
                                         if consensus else None)
    if model is not None:
        labels = {k: set(model.get(str(items[k].get("yok_id"))) or []) for k in common}
        js = [jaccard(labels[k], panel) for k, panel in consensus.items()]
        out["model_vs_consensus"] = ({"items": len(consensus), **micro_prf((labels[k], v) for k, v in consensus.items()),
                                      "mean_jaccard": round(sum(js) / len(js), 3)}
                                     if consensus else   # Step 168: nothing to compare is not a score of zero
                                     {"items": 0, "precision": None, "recall": None, "f1": None, "mean_jaccard": None})
        if common:
            # Two annotators who seldom agree leave a small consensus, which caps the precision against it.
            single = {n: micro_prf((labels[k], set(per[n][k])) for k in common) for n in names}
            out["model_vs_annotator"] = single
            out["model_vs_annotator_f1"] = {"min": min(v["f1"] for v in single.values()),
                                            "max": max(v["f1"] for v in single.values())}
            votes = [sum(x in per[n][k] for n in names) for k in common for x in labels[k]]
            if votes:
                out["model_labels_chosen_pct"] = {"any": round(100 * sum(v > 0 for v in votes) / len(votes), 1),
                                                  "all": round(100 * sum(v == len(names) for v in votes) / len(votes), 1)}
    return out


def identity(export: Dict[str, Any], overlaps: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    items, per, done = task_labels(export, "identity")
    out = {"items": len(items), "finished_by_annotator": done, **nominal(per, IDENTITY)}
    cons = out.pop("_consensus")
    decided = [v for v in cons.values() if v]
    out["consensus_correct_pct"] = round(100 * decided.count("correct") / len(decided), 1) if decided else None
    if overlaps is not None:
        groups: Dict[str, List[float]] = {}
        for k, v in cons.items():
            ov = overlaps.get(str(items[k].get("yok_id")))
            if v and ov is not None and ov == ov:
                groups.setdefault(v, []).append(ov)
        out["overlap_by_consensus"] = {v: {"members": len(xs), "median": round(statistics.median(xs), 3)}
                                       for v, xs in sorted(groups.items())}
    return out


def nonmatch(export: Dict[str, Any], models: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    """Work-level: every (item, work) labelled by every active annotator. ``models``: name -> {"item:wid": reason}."""
    items, per, done = task_labels(export, "nonmatch")
    flat = {a: {f"{i}:{w}": r for i, v in rows.items() for w, r in v.items()} for a, rows in per.items()}
    works_total = sum(len(i.get("works") or []) for i in items.values())
    out = {"items": len(items), "works": works_total, "finished_by_annotator": done, **nominal(flat, NONMATCH)}
    cons = out.pop("_consensus")
    decided = [v for v in cons.values() if v]
    out["consensus_reason_pct"] = _shares(decided, NONMATCH)
    if models:
        out["models_vs_consensus"] = {m: _versus(cons, labels) for m, labels in sorted(models.items())}
        mm = {k: majority_label(models[m].get(k) for m in models) for k in cons}
        out["model_majority_vs_consensus"] = _versus(cons, mm)
    return out


def run(export: Dict[str, Any], out: Path, llm_majority: Optional[Dict[str, Optional[str]]] = None,
        model_areas: Optional[Dict[str, Sequence[str]]] = None, overlaps: Optional[Dict[str, float]] = None,
        nonmatch_models: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    export = pseudonymise(export)
    summary = {"bio": bio(export, llm_majority), "areas": areas(export, model_areas),
               "identity": identity(export, overlaps), "nonmatch": nonmatch(export, nonmatch_models),
               "min_share": MIN_SHARE}
    out.mkdir(parents=True, exist_ok=True)
    (out / "panel.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--export", type=Path)
    src.add_argument("--mongo")
    ap.add_argument("--db", default="yok_portal")
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--derived", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--llm-majority", type=Path, help="JSON {yok_id: yes/no/null} from the three-LLM panel")
    ap.add_argument("--nonmatch-models", type=Path, help='JSON {model: {"item:wid": reason}}')
    args = ap.parse_args(argv)
    if args.export:
        export = load_export(args.export.expanduser())
    else:
        from pymongo import MongoClient

        export = read_mongo(MongoClient(args.mongo, serverSelectionTimeoutMS=5000)[args.db])
    from .dataset import load
    from .identity import overlap

    data = load(args.snapshot.expanduser(), args.derived.expanduser())
    model_areas = {str(r["yok_id"]): sorted(((r.get("research_areas") or {}).get("ollama_subfields_en")) or [])
                   for r in data.catalogue}
    overlaps = {str(r["yok_id"]): overlap(r)["overlap"] for r in data.catalogue}
    read = lambda p: json.loads(p.expanduser().read_text(encoding="utf-8")) if p else None  # noqa: E731
    summary = run(export, args.out.expanduser(), read(args.llm_majority), model_areas, overlaps,
                  read(args.nonmatch_models))
    print(json.dumps({k: {"items": v.get("items"), "finished": v.get("finished_by_annotator")}
                      for k, v in summary.items() if isinstance(v, dict)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
