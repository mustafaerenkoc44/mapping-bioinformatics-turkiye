"""Validation samples for the community definition and the LLM sub-field labels.

``python -m mbt.validation sample ...`` draws seeded, stratified samples and writes
anonymous dossiers (no names, YOK ids, e-mails or universities; rank, department category,
research-area keywords and up to 25 publication titles with years and venues) plus a private
key file mapping sample ids to records. The dossiers are labelled independently by three
labellers; ``python -m mbt.validation score ...`` computes agreement and accuracy.

Tasks:
- community: 100 catalogue members + 100 scored records outside the catalogue (the near
  misses first: highest scores below the threshold). Question: is this a bioinformatics
  researcher (develops, or substantially applies, computational methods for biological or
  biomedical data)? Labels: yes / no / unsure.
- subfields: 100 catalogue members; labellers pick which of the curated sub-fields apply.

BIB revision (snapshot 2026-12-03): the community task covers every catalogue member (so the three-LLM majority
can be set against the human panel, ``mbt.panel``) plus 100 records outside. ``python -m mbt.validation score``
reads the labellers' files (``<labeller>.json``: ``{"community": {sample id: yes/no/unsure}, "subfields":
{sample id: [areas]}}``) and writes the scores with an analysis of where the labellers disagree (aggregates only)
and, privately, ``llm_majority.json`` ({yok_id: yes/no/null}) for ``mbt.panel``.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import classify
from .dataset import Data, load, plausible_year

SEED = 20261101
MAX_TITLES = 25
SCORE_BANDS = (100, 200, 300, 500)          # total score bands for the disagreement analysis (catalogue: >= 200)


def dossier(rec: Dict[str, Any], ref_year: int) -> Dict[str, Any]:
    yok = (rec.get("affiliation") or {}).get("yok") or {}
    areas = rec.get("research_areas") or {}
    works = []
    for w in rec.get("works") or []:
        if w.get("type") in ("article", "review", "proceedings", "proceedings-article", "preprint"):
            works.append((plausible_year(w.get("year"), ref_year) or 0, w.get("title") or "", w.get("venue") or ""))
    works.sort(key=lambda t: -t[0])
    return {
        "rank": classify.rank((rec.get("personal") or {}).get("title", "")),
        "department_category": classify.department_category(yok.get("faculty", ""), yok.get("department", "")),
        "department": yok.get("department", ""),
        "yok_research_areas": list(areas.get("yok") or []),
        "yok_keywords": list(areas.get("yok_expertise_keywords") or [])[:15],
        "publications": [{"year": y or None, "title": t, "venue": v} for y, t, v in works[:MAX_TITLES]],
    }


def sample_community(data: Data, n_in: Optional[int] = 100, n_out: int = 100, seed: int = SEED) -> List[Dict[str, Any]]:
    """``n_in`` catalogue members (None: all of them) + ``n_out`` outside (half near misses, half random)."""
    people = data.people().set_index("yok_id")
    rng = random.Random(seed)
    inside = sorted(r["yok_id"] for r in data.records if r.get("in_catalog"))
    n_in = len(inside) if n_in is None else n_in
    outside = sorted((r["yok_id"] for r in data.records if not r.get("in_catalog")),
                     key=lambda y: (-int(people.loc[y, "total_score"]), y))
    picked_in = rng.sample(inside, min(n_in, len(inside)))
    near = outside[: n_out // 2]
    rest = [y for y in outside if y not in set(near)]
    picked_out = near + rng.sample(rest, min(n_out - len(near), len(rest)))
    stratum = {y: "near_miss" for y in near}
    chosen = [(y, True) for y in picked_in] + [(y, False) for y in picked_out]
    rng.shuffle(chosen)
    return [{"sample_id": f"C{i + 1:03d}", "yok_id": y, "in_catalog": inside_flag,
             "stratum": "catalogue" if inside_flag else stratum.get(y, "random_outside")}
            for i, (y, inside_flag) in enumerate(chosen)]


def sample_subfields(data: Data, n: int = 100, seed: int = SEED + 1) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    members = sorted(r["yok_id"] for r in data.catalogue
                     if ((r.get("research_areas") or {}).get("ollama_subfields_en")))
    return [{"sample_id": f"S{i + 1:03d}", "yok_id": y} for i, y in enumerate(rng.sample(members, min(n, len(members))))]


def write_task(data: Data, keys: List[Dict[str, Any]], out: Path, task: str) -> None:
    by_id = {r["yok_id"]: r for r in data.records}
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{task}_dossiers.jsonl").open("w", encoding="utf-8") as fh:
        for k in keys:
            fh.write(json.dumps({"sample_id": k["sample_id"], **dossier(by_id[k["yok_id"]], data.ref_year)},
                                ensure_ascii=False) + "\n")
    with (out / f"{task}_key.private.jsonl").open("w", encoding="utf-8") as fh:
        for k in keys:
            row = dict(k)
            if task == "subfields":
                row["portal_labels"] = sorted(((by_id[k["yok_id"]].get("research_areas") or {})
                                               .get("ollama_subfields_en")) or [])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    cats = sorted({c for p in pairs for c in p})
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == c for x, _ in pairs) / n) * (sum(y == c for _, y in pairs) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def majority(labels: Sequence[Optional[str]]) -> Optional[str]:
    votes = [l for l in labels if l in ("yes", "no")]
    if len(votes) < 2:
        return None
    yes = votes.count("yes")
    if yes * 2 == len(votes):
        return None
    return "yes" if yes * 2 > len(votes) else "no"


def score_community(key: List[Dict[str, Any]], labels: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    """labels: labeller -> {sample_id: yes/no/unsure}. Catalogue vs panel majority."""
    names = sorted(labels)
    rows = []
    for k in key:
        votes = [labels[n].get(k["sample_id"]) for n in names]
        rows.append({"in": k["in_catalog"], "panel": majority(votes), "stratum": k.get("stratum")})
    decided = [r for r in rows if r["panel"]]
    tp = sum(r["in"] and r["panel"] == "yes" for r in decided)
    fp = sum(r["in"] and r["panel"] == "no" for r in decided)
    fn = sum((not r["in"]) and r["panel"] == "yes" for r in decided)
    tn = sum((not r["in"]) and r["panel"] == "no" for r in decided)
    kappas = {f"{a}~{b}": cohen_kappa([labels[a].get(k["sample_id"]) for k in key],
                                      [labels[b].get(k["sample_id"]) for k in key])
              for i, a in enumerate(names) for b in names[i + 1:]}
    out = {"samples": len(rows), "decided": len(decided), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": round(tp / (tp + fp), 3) if tp + fp else None,
           "recall_in_sample": round(tp / (tp + fn), 3) if tp + fn else None,
           "pairwise_kappa": kappas}
    # Per sampling stratum: how many dossiers the panel decided and the share judged "yes". The outside
    # strata are not proportional samples, so this, not recall_in_sample, describes the records outside.
    strata = sorted({r["stratum"] for r in decided if r["stratum"]})
    if strata:
        out["by_stratum"] = {}
        for st in strata:
            cell = [r for r in decided if r["stratum"] == st]
            out["by_stratum"][st] = {"decided": len(cell),
                                     "yes_pct": round(100 * sum(r["panel"] == "yes" for r in cell) / len(cell), 1)}
    return out


def score_subfields(key: List[Dict[str, Any]], labels: Dict[str, Dict[str, List[str]]]) -> Dict[str, Any]:
    """Micro precision/recall/F1 of the portal labels against the panel (labels chosen by >= 2)."""
    names = sorted(labels)
    tp = fp = fn = 0
    for k in key:
        counts: Dict[str, int] = {}
        for n in names:
            for lab in set(labels[n].get(k["sample_id"]) or []):
                counts[lab] = counts.get(lab, 0) + 1
        panel = {lab for lab, c in counts.items() if c >= 2}
        portal = set(k.get("portal_labels") or [])
        tp, fp, fn = tp + len(portal & panel), fp + len(portal - panel), fn + len(panel - portal)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"samples": len(key), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def score_band(score: float) -> str:
    low = 0
    for cut in SCORE_BANDS:
        if score < cut:
            return f"{low}-{cut - 1}"
        low = cut
    return f"{low}+"


def features(data: Data, key: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Sample id -> the groups the disagreement analysis splits by (no identifiers)."""
    people = data.people().set_index("yok_id")
    by_id = {r["yok_id"]: r for r in data.records}
    out = {}
    for k in key:
        rec = by_id[k["yok_id"]]
        d = dossier(rec, data.ref_year)
        n = len(d["publications"])
        out[k["sample_id"]] = {"stratum": k.get("stratum") or ("catalogue" if k["in_catalog"] else "outside"),
                               "department_category": d["department_category"], "rank": d["rank"],
                               "total_score": score_band(float(people.loc[k["yok_id"], "total_score"])),
                               "titles_shown": "<10" if n < 10 else ("10-24" if n < MAX_TITLES else "25")}
    return out


def disagreement(key: List[Dict[str, Any]], labels: Dict[str, Dict[str, str]],
                 groups: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    """Where the labellers' community answers differ: overall, by group, and each labeller's yes share by group."""
    names = sorted(labels)
    cells: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    yes: Dict[str, Dict[str, Dict[str, List[int]]]] = {n: defaultdict(lambda: defaultdict(lambda: [0, 0])) for n in names}
    split = total = 0
    for k in key:
        votes = [labels[n].get(k["sample_id"]) for n in names]
        if any(v is None for v in votes):
            continue
        differ = len(set(votes)) > 1
        total, split = total + 1, split + differ
        for g, v in groups[k["sample_id"]].items():
            cells[g][v][0] += 1
            cells[g][v][1] += differ
            for n, vote in zip(names, votes):
                yes[n][g][v][0] += 1
                yes[n][g][v][1] += vote == "yes"
    pct = lambda c: {"samples": c[0], "pct": round(100 * c[1] / c[0], 1) if c[0] else None}  # noqa: E731
    return {"samples_all_labelled": total, "split_pct": round(100 * split / total, 1) if total else None,
            "split_by": {g: {v: pct(c) for v, c in sorted(vals.items())} for g, vals in sorted(cells.items())},
            "yes_share_by": {n: {g: {v: pct(c) for v, c in sorted(vals.items())} for g, vals in sorted(per.items())}
                             for n, per in yes.items()}}


def read_labels(directory: Path) -> Dict[str, Dict[str, Any]]:
    """labeller -> {"community": {...}, "subfields": {...}} from ``<labeller>.json`` files."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.json"))}


def _read_key(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(data: Data, folder: Path, labels: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Optional[str]]]:
    """(scores with aggregates only, the private yok_id -> majority map)."""
    ckey = _read_key(folder / "community_key.private.jsonl")
    community = {n: v.get("community") or {} for n, v in labels.items() if v.get("community")}
    out: Dict[str, Any] = {"labellers": {n: v.get("model") or n for n, v in sorted(labels.items())}}
    if community:
        out["community"] = score_community(ckey, community)
        out["community"]["label_counts"] = {n: dict(Counter(v.values())) for n, v in sorted(community.items())}
        out["community"]["strata"] = dict(Counter(k.get("stratum") or "unknown" for k in ckey))
        out["community"]["disagreement"] = disagreement(ckey, community, features(data, ckey))
    sub = {n: v.get("subfields") or {} for n, v in labels.items() if v.get("subfields")}
    if sub:
        out["subfields"] = score_subfields(_read_key(folder / "subfields_key.private.jsonl"), sub)
    names = sorted(community)
    llm = {k["yok_id"]: majority([community[n].get(k["sample_id"]) for n in names]) for k in ckey} if community else {}
    return out, llm


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    for name in ("--snapshot", "--derived", "--out"):
        s.add_argument(name, required=True, type=Path)
    s.add_argument("--catalogue", default="100", help='catalogue members in the community task, or "all"')
    s.add_argument("--outside", type=int, default=100)
    c = sub.add_parser("score")
    for name in ("--snapshot", "--derived", "--folder", "--labels", "--out"):
        c.add_argument(name, required=True, type=Path)
    args = ap.parse_args(argv)
    data = load(args.snapshot.expanduser(), args.derived.expanduser())
    if args.cmd == "score":
        folder = args.folder.expanduser()
        scores, llm = score(data, folder, read_labels(args.labels.expanduser()))
        scores["design"] = (f"community: {len(llm)} samples; majority of yes/no votes; "
                            f"subfields: labels chosen by >= 2 labellers")
        out = args.out.expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        (folder / "llm_majority.json").write_text(json.dumps(llm, indent=1), encoding="utf-8")
        print(json.dumps({"labellers": sorted(scores["labellers"]), "community_samples": len(llm)}))
        return 0
    out = args.out.expanduser() / data.label
    n_in = None if args.catalogue == "all" else int(args.catalogue)
    write_task(data, sample_community(data, n_in=n_in, n_out=args.outside), out, "community")
    write_task(data, sample_subfields(data), out, "subfields")
    print(json.dumps({"out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
