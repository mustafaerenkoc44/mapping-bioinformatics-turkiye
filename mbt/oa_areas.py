"""Area analysis from OpenAlex alone (BIB revision, editor's comment 3; owner's decision 2026-12-03: both ways).

The paper's area results rest on LLM labels (the portal's curated areas per member, ``mbt.topics``). Here the
same results are rebuilt without any LLM label, from the OpenAlex primary topics of each member's
bioinformatics works:

* ``native``  OpenAlex's own subfields: a member carries a subfield when at least ``MIN_SHARE`` of their works
              with a topic fall in it (at most ``MAX_LABELS``, members with fewer than ``MIN_WORKS`` such works
              stay unlabelled), the same 1-3 labels per member as the LLM areas;
* ``mapped``  the curated areas through a topic-to-area table: every OpenAlex topic of the community's works is
              mapped to at most two areas (or none) by three labellers independently (the authors' LLM
              assistant, Codex and Grok; files in ``mbt/reference/topic_areas/``, public: topic ids and area
              names only); an area is kept for a topic when a majority of the labellers chose it. Members then
              carry areas by the same share rule.

For each labelling: labels per member and members per label, co-authors sharing labels against a permutation
null (``mbt.topics.coauthor_area_overlap``) and department-culture profiles. ``mapped`` is compared with the LLM
areas (per-member Jaccard, micro precision/recall against the LLM areas, Spearman correlation of the members
per area and of the culture-profile cells); ``native`` through a member cross-table (LLM area x OpenAlex
subfield, lift). Only aggregates are written.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd

from . import network
from .dataset import Data, bio_works
from .openalex import work_key
from .topics import areas_of, coauthor_area_overlap, community_works, culture_area_profiles, topic_key

MIN_SHARE = 0.2
MAX_LABELS = 3
MIN_WORKS = 3
MAX_AREAS_PER_TOPIC = 2
REFERENCE = Path(__file__).resolve().parent / "reference" / "topic_areas"
NONE = "none"


def member_topics(data: Data, works: Dict[str, Dict[str, Any]]) -> Dict[str, Counter]:
    """Member -> OpenAlex primary topic id -> bioinformatics works."""
    out: Dict[str, Counter] = {}
    for rec in data.catalogue:
        c = Counter()
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            w = works.get(work_key((work.get("ids") or {}).get("openalex")))
            t = topic_key((w or {}).get("primary_topic"))
            if t:
                c[t] += 1
        out[rec["yok_id"]] = c
    return out


def top_labels(counts: Counter, total: int, min_share: float = MIN_SHARE, max_labels: int = MAX_LABELS,
               min_works: int = MIN_WORKS) -> Set[str]:
    """Labels holding at least ``min_share`` of ``total`` works, the ``max_labels`` largest (ties by name)."""
    if total < min_works:
        return set()
    ranked = sorted(((n, k) for k, n in counts.items() if n / total >= min_share), key=lambda x: (-x[0], x[1]))
    return {k for _, k in ranked[:max_labels]}


def native_labels(topics_of: Dict[str, Counter], subfield_of: Dict[str, str]) -> Dict[str, Set[str]]:
    out = {}
    for yid, c in topics_of.items():
        sub = Counter()
        for t, n in c.items():
            if subfield_of.get(t):
                sub[subfield_of[t]] += n
        out[yid] = top_labels(sub, sum(c.values()))
    return out


def mapped_labels(topics_of: Dict[str, Counter], topic_areas: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    """A work counts once for every area its topic maps to; shares are over the member's works with a topic."""
    out = {}
    for yid, c in topics_of.items():
        areas = Counter()
        for t, n in c.items():
            for a in topic_areas.get(t, ()):
                areas[a] += n
        out[yid] = top_labels(areas, sum(c.values()))
    return out


# ----------------------------------------------------------------------------- the topic-to-area table
def read_labellers(directory: Path = REFERENCE) -> Dict[str, Dict[str, List[str]]]:
    """labeller -> {topic id: [areas] or ["none"]} from ``<labeller>.json`` files."""
    out = {}
    for path in sorted(Path(directory).glob("*.json")):
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))["topics"]
    return out


def majority_map(labellers: Dict[str, Dict[str, List[str]]], allowed: Iterable[str]) -> Dict[str, Set[str]]:
    """Topic -> areas chosen by a majority of the labellers (unknown areas are ignored)."""
    allowed = set(allowed)
    n = len(labellers)
    topics = {t for labels in labellers.values() for t in labels}
    out = {}
    for t in sorted(topics):
        votes = Counter(a for labels in labellers.values() for a in set(labels.get(t) or []) if a in allowed)
        out[t] = {a for a, v in votes.items() if v * 2 > n}
    return out


def table_agreement(labellers: Dict[str, Dict[str, List[str]]]) -> Dict[str, Any]:
    """Pairwise mean Jaccard of the labellers' area sets per topic ("none" as its own label)."""
    names = sorted(labellers)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(set(labellers[a]) & set(labellers[b]))
            js = []
            for t in shared:
                x, y = set(labellers[a][t] or [NONE]), set(labellers[b][t] or [NONE])
                js.append(len(x & y) / len(x | y))
            out[f"{a}~{b}"] = {"topics": len(shared), "mean_jaccard": round(sum(js) / len(js), 3) if js else None,
                               "identical_pct": round(100 * sum(j == 1 for j in js) / len(js), 1) if js else None}
    return out


# ----------------------------------------------------------------------------- analyses and comparison
def landscape(labels: Dict[str, Set[str]], people: pd.DataFrame, core, names: Iterable[str]) -> Dict[str, Any]:
    labelled = {k: v for k, v in labels.items() if v}
    per = Counter(a for v in labelled.values() for a in v)
    return {"labelled_members": len(labelled),
            "labels_per_member": round(sum(len(v) for v in labelled.values()) / len(labelled), 2) if labelled else None,
            "members_per_label": dict(per.most_common()),
            "coauthor_overlap": coauthor_area_overlap(core, labelled),
            "_culture": culture_area_profiles(people, labelled, sorted(set(names) | set(per)))}


def spearman(a: Dict[str, float], b: Dict[str, float]) -> Optional[float]:
    keys = sorted(set(a) | set(b))
    if len(keys) < 3:
        return None
    x = pd.Series([a.get(k, 0) for k in keys]).rank()
    y = pd.Series([b.get(k, 0) for k in keys]).rank()
    r = x.corr(y)
    return round(float(r), 3) if r == r else None


def compare(llm: Dict[str, Set[str]], other: Dict[str, Set[str]]) -> Dict[str, Any]:
    both = [k for k in llm if llm[k] and other.get(k)]
    tp = sum(len(llm[k] & other[k]) for k in both)
    fp = sum(len(other[k] - llm[k]) for k in both)
    fn = sum(len(llm[k] - other[k]) for k in both)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    js = [len(llm[k] & other[k]) / len(llm[k] | other[k]) for k in both]
    count = lambda lab: Counter(a for v in lab.values() for a in v)  # noqa: E731
    return {"members_labelled_by_both": len(both),
            "mean_jaccard": round(sum(js) / len(js), 3) if js else None,
            "members_sharing_an_area_pct": round(100 * sum(j > 0 for j in js) / len(js), 1) if js else None,
            "precision_vs_llm": round(p, 3), "recall_vs_llm": round(r, 3),
            "spearman_members_per_area": spearman(count(llm), count(other))}


def crosstab(llm: Dict[str, Set[str]], native: Dict[str, Set[str]], min_members: int = 3) -> pd.DataFrame:
    both = [k for k in llm if llm[k] and native.get(k)]
    n = len(both)
    a_count, s_count, pair = Counter(), Counter(), Counter()
    for k in both:
        a_count.update(llm[k])
        s_count.update(native[k])
        pair.update((a, s) for a in llm[k] for s in native[k])
    rows = [{"llm_area": a, "openalex_subfield": s, "members": m,
             "lift": round((m / n) / ((a_count[a] / n) * (s_count[s] / n)), 2)}
            for (a, s), m in pair.items() if m >= min_members]
    return (pd.DataFrame(rows).sort_values(["llm_area", "lift"], ascending=[True, False])
            if rows else pd.DataFrame(columns=["llm_area", "openalex_subfield", "members", "lift"]))


def topic_list(works: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """The community's OpenAlex topics (public names) for the mapping task."""
    counts, info = Counter(), {}
    for w in works.values():
        pt = w.get("primary_topic") or {}
        t = topic_key(pt)
        if t:
            counts[t] += 1
            info[t] = (pt.get("display_name"), (pt.get("subfield") or {}).get("display_name"),
                       (pt.get("field") or {}).get("display_name"))
    return pd.DataFrame([{"topic": t, "name": info[t][0], "subfield": info[t][1], "field": info[t][2], "works": n}
                         for t, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))])


def run(data: Data, out: Path, labellers: Optional[Dict[str, Dict[str, List[str]]]] = None) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    people = data.people().set_index("yok_id")
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    works = community_works(data)
    topic_list(works).to_csv(out / "topics_to_map.csv", index=False)
    topics_of = member_topics(data, works)
    subfield_of = {topic_key(w.get("primary_topic")): ((w.get("primary_topic") or {}).get("subfield") or {}).get("display_name")
                   for w in works.values() if topic_key(w.get("primary_topic"))}
    llm = {r["yok_id"]: set(areas_of(r)) for r in data.catalogue}
    area_names = sorted({a for v in llm.values() for a in v})
    summary: Dict[str, Any] = {"members": len(llm), "min_share": MIN_SHARE, "max_labels": MAX_LABELS,
                               "min_works": MIN_WORKS}
    results = {"llm": landscape(llm, people, core, area_names)}
    native = native_labels(topics_of, subfield_of)
    results["native"] = landscape(native, people, core, [])
    crosstab(llm, native).to_csv(out / "llm_area_x_openalex_subfield.csv", index=False)
    labellers = read_labellers() if labellers is None else labellers
    summary["mapping"] = {"labellers": sorted(labellers), "available": len(labellers) >= 2}
    if len(labellers) >= 2:
        table = majority_map(labellers, area_names)
        summary["mapping"].update({"topics": len(table), "topics_with_area": sum(1 for v in table.values() if v),
                                   "agreement": table_agreement(labellers)})
        mapped = mapped_labels(topics_of, table)
        results["mapped"] = landscape(mapped, people, core, area_names)
        summary["mapped_vs_llm"] = compare(llm, mapped)
        cells = lambda df: {f"{i}|{c}": float(v) for i, row in df.drop(index="Labelled members", errors="ignore").iterrows()  # noqa: E731
                            for c, v in row.items()}
        summary["mapped_vs_llm"]["spearman_culture_profiles"] = spearman(cells(results["llm"]["_culture"]),
                                                                          cells(results["mapped"]["_culture"]))
    for name, res in results.items():
        res.pop("_culture").to_csv(out / f"culture_profiles_{name}.csv")
        summary[name] = res
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
