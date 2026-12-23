"""Section "Research themes and specialization".

- Sub-field landscape from the portal's LLM sub-field labels (people per area, area
  co-occurrence, university profiles) and from OpenAlex primary topics of the distinct
  bioinformatics works.
- Revealed comparative advantage (RCA) of the community against all works worldwide and
  against all works with a Turkish affiliation (2000-2025), restricted to the core
  bioinformatics topics the community publishes in: topics whose OpenAlex field is
  Biochemistry, Genetics and Molecular Biology or Computer Science (CORE_FIELDS), so that
  clinical, agricultural and other applied topics do not dominate the comparison.
- Face validity of the LLM labels: OpenAlex topics most over-represented (lift) among the
  members carrying each label.
- Emerging themes: yearly share of the community's bioinformatics works on single-cell,
  deep learning, protein structure prediction and COVID-19 (title or topic match).
- Do co-authors share sub-fields? Jaccard overlap on ties vs a label-permutation null.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data, bio_works, plausible_year
from .institutions import fold
from .openalex import work_key

SEED = 20261101
# Table S2 (face validity of the sub-field labels): a topic needs at least this many works of the label's
# members (BIB revision: 3 -> 5; an annotator noted unrelated topic matches, and some rows rested on three
# works).
LIFT_MIN_WORKS = 5
# OpenAlex fields (id -> name) whose topics count as core bioinformatics topics for the RCA.
CORE_FIELDS = {"13": "Biochemistry, Genetics and Molecular Biology", "17": "Computer Science"}
EMERGING = {
    "Single-cell": r"single[- ]cell|scrna|single[- ]nucle",
    "Deep learning": r"deep learning|neural network|transformer|convolutional|graph neural|large language model",
    "Protein structure prediction": r"alphafold|structure prediction|protein folding",
    "COVID-19": r"covid|sars-cov-2|coronavirus",
    # Broader structural biology (titles or OpenAlex topics such as "Protein Structure and
    # Dynamics"), to compare the years before and after AlphaFold 2 (2021).
    "Structural biology": r"protein structure|structure prediction|alphafold|protein folding|"
                          r"molecular dynamics|molecular docking|homology model",
}


def areas_of(rec: Dict[str, Any]) -> List[str]:
    return sorted({a for a in ((rec.get("research_areas") or {}).get("ollama_subfields_en") or []) if a})


def community_works(data: Data) -> Dict[str, Dict[str, Any]]:
    """Distinct bioinformatics works of the catalogue with an OpenAlex record: id -> record."""
    oa = data.oa_works()
    out = {}
    for rec in data.catalogue:
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            key = work_key((work.get("ids") or {}).get("openalex"))
            if key and key in oa:
                out[key] = oa[key]
    return out


def topic_key(topic: Optional[Dict[str, Any]]) -> str:
    return str((topic or {}).get("id") or "").rstrip("/").rsplit("/", 1)[-1]


def rca_table(community: Counter, baseline: Dict[str, Dict[str, Any]], names: Dict[str, str],
              min_works: int = 5) -> pd.DataFrame:
    topics = [t for t in community if t in baseline]
    if not topics:
        return pd.DataFrame(columns=["topic", "name", "works", "share_pct", "baseline_share_pct", "rca", "stable"])
    n_c = sum(community[t] for t in topics)
    n_b = sum(baseline[t]["count"] for t in topics)
    rows = []
    for t in topics:
        share_c, share_b = community[t] / n_c, baseline[t]["count"] / n_b
        rows.append({"topic": t, "name": names.get(t) or baseline[t].get("name"), "works": community[t],
                     "share_pct": round(100 * share_c, 2), "baseline_share_pct": round(100 * share_b, 3),
                     "rca": round(share_c / share_b, 2) if share_b else None})
    df = pd.DataFrame(rows).sort_values("rca", ascending=False)
    df["stable"] = df["works"] >= min_works
    return df


def emerging(data: Data, works: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for w in works.values():
        year = plausible_year(w.get("publication_year"), data.ref_year)
        if not year:
            continue
        text = " ".join([w.get("title") or ""] + [(t or {}).get("display_name", "") for t in w.get("topics") or []]).lower()
        row = {"year": year}
        for name, pattern in EMERGING.items():
            row[name] = int(bool(re.search(pattern, text)))
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["year", "works", *EMERGING, *[f"{k} share_pct" for k in EMERGING]])
    out = df.groupby("year").agg(works=("year", "size"), **{k: (k, "sum") for k in EMERGING}).reset_index()
    for k in EMERGING:
        out[f"{k} share_pct"] = (100 * out[k] / out["works"]).round(1)
    return out


def coauthor_area_overlap(core: nx.Graph, areas: Dict[str, Set[str]], n_perm: int = 1000) -> Dict[str, Any]:
    edges = [(a, b) for a, b in core.edges() if areas.get(a) and areas.get(b)]
    if not edges:
        return {}
    def mean_jaccard(lab):
        return float(np.mean([len(lab[a] & lab[b]) / len(lab[a] | lab[b]) for a, b in edges]))
    obs = mean_jaccard(areas)
    nodes = sorted({v for e in edges for v in e})
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(nodes)
        null.append(mean_jaccard({a: areas[b] for a, b in zip(nodes, perm)}))
    return {"edges": len(edges), "mean_jaccard": round(obs, 3), "null_mean": round(float(np.mean(null)), 3),
            "p_value": round(float((np.sum(np.array(null) >= obs) + 1) / (n_perm + 1)), 4)}


def culture_area_profiles(people: pd.DataFrame, labelled: Dict[str, Set[str]], area_names) -> pd.DataFrame:
    """Share (%) of each department culture's labelled members carrying each sub-field label."""
    culture = people["culture"]
    groups = sorted({culture[y] for y in labelled})
    if not groups:
        return pd.DataFrame(index=pd.Index([], name="area"))
    table = pd.DataFrame(0.0, index=list(area_names), columns=groups)
    size = Counter(culture[y] for y in labelled)
    for yid, v in labelled.items():
        for a in v:
            table.loc[a, culture[yid]] += 1
    table = (100 * table / pd.Series(size)).round(1)
    table.loc["Labelled members"] = [size[c] for c in groups]
    return table.rename_axis("area")


def area_topic_lift(member_works: Dict[str, Dict[str, str]], labelled: Dict[str, set], areas: Any,
                    min_works: int = LIFT_MIN_WORKS, top: int = 5) -> List[Dict[str, Any]]:
    """Table S2: per sub-field label, the OpenAlex primary topics most over-represented among its members'
    bioinformatics works (lift = the topic's share of these works / its share of all members' works), at most
    ``top`` topics with at least ``min_works`` works each and a lift above 1. ``member_works``: member ->
    {work id: primary topic}. Step 170: each work counts once, however many of the members wrote it (a work of five
    members counted five times), and a topic with lift 1 or below is not over-represented, so it is not listed."""
    def topic_counts(members: Iterable[str]) -> Counter:
        works: Dict[str, str] = {}
        for yid in members:
            works.update(member_works.get(yid, {}))
        return Counter(works.values())

    overall = topic_counts(member_works)
    total = sum(overall.values())
    rows = []
    for area in areas:
        in_area = topic_counts(yid for yid, v in labelled.items() if area in v)
        n_in = sum(in_area.values())
        scored = [(t, n, (n / n_in) / (overall[t] / total)) for t, n in in_area.items() if n >= min_works and n_in]
        scored = [s for s in scored if s[2] > 1]
        for t, n, lift in sorted(scored, key=lambda x: -x[2])[:top]:
            rows.append({"area": area, "openalex_topic": t, "works": n, "lift": round(lift, 2)})
    return rows


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    people = data.people().set_index("yok_id")
    areas = {r["yok_id"]: set(areas_of(r)) for r in data.catalogue}
    labelled = {k: v for k, v in areas.items() if v}
    per_area = Counter(a for v in labelled.values() for a in v)
    n_lab = len(labelled)
    pd.DataFrame([{"area": a, "members": n, "pct_of_labelled": round(100 * n / n_lab, 1)}
                  for a, n in per_area.most_common()]).to_csv(out / "areas.csv", index=False)

    co = Counter()
    for v in labelled.values():
        for a, b in itertools.combinations(sorted(v), 2):
            co[(a, b)] += 1
    pd.DataFrame([{"area_a": a, "area_b": b, "members": n} for (a, b), n in co.most_common()]).to_csv(
        out / "area_cooccurrence.csv", index=False)

    unis = people.loc[list(labelled)].groupby("university").size()
    big = sorted(unis[unis >= 5].index)
    heat = pd.DataFrame(0.0, index=big, columns=sorted(per_area))
    for yid, v in labelled.items():
        uni = people.loc[yid, "university"]
        if uni in heat.index:
            for a in v:
                heat.loc[uni, a] += 1
    heat = (100 * heat.div(unis[big], axis=0)).round(1)
    heat.rename_axis("university").to_csv(out / "university_area_profiles.csv")
    culture_area_profiles(people, labelled, sorted(per_area)).to_csv(out / "culture_area_profiles.csv")

    works = community_works(data)
    topic_counts, subfield_counts, names, sub_names, topic_sub, topic_field = Counter(), Counter(), {}, {}, {}, {}
    for w in works.values():
        pt = w.get("primary_topic") or {}
        t = topic_key(pt)
        if not t:
            continue
        topic_counts[t] += 1
        names[t] = pt.get("display_name")
        sf = topic_key(pt.get("subfield"))
        subfield_counts[sf] += 1
        sub_names[sf] = (pt.get("subfield") or {}).get("display_name")
        topic_sub[t] = sf
        # OpenAlex subfield ids start with their field id (subfield 1312 lies in field 13).
        topic_field[t] = topic_key(pt.get("field")) or sf[:2]
    pd.DataFrame([{"topic": t, "name": names[t], "subfield": sub_names.get(topic_sub[t]),
                   "field": topic_field.get(t), "works": n}
                  for t, n in topic_counts.most_common()]).to_csv(out / "topics.csv", index=False)
    core_counts = Counter({t: n for t, n in topic_counts.items() if topic_field.get(t) in CORE_FIELDS})

    summary: Dict[str, Any] = {"labelled_members": n_lab, "areas": len(per_area),
                               "top_areas": dict(per_area.most_common(5)),
                               "works_with_topic": int(sum(topic_counts.values())),
                               "distinct_topics": len(topic_counts), "distinct_subfields": len(subfield_counts),
                               "core_fields": {"fields": [CORE_FIELDS[k] for k in sorted(CORE_FIELDS)],
                                               "topics": len(core_counts), "works": int(sum(core_counts.values())),
                                               "share_pct": round(100 * sum(core_counts.values()) /
                                                                  max(1, sum(topic_counts.values())), 1)}}
    base_dir = data.openalex_dir.parent.parent / "baselines" / data.openalex_dir.name if data.openalex_dir else None
    baselines = {}
    for name in ("world", "turkiye"):
        path = base_dir / f"topics_{name}.json" if base_dir else None
        if path and path.exists():
            baselines[name] = json.loads(path.read_text(encoding="utf-8"))["groups"]
    comparisons = [(f"community_vs_{name}", core_counts, base, 5) for name, base in baselines.items()]
    for name, counts, base, min_works in comparisons:
        table = rca_table(counts, base, names, min_works=min_works)
        table.to_csv(out / f"rca_{name}.csv", index=False)
        stable = table[table["stable"]]
        summary[f"rca_{name}"] = {"topics_compared": len(table), "stable_topics": len(stable),
                                  "top": stable.head(5)[["name", "works", "rca"]].values.tolist(),
                                  "bottom": stable.tail(5)[["name", "works", "rca"]].values.tolist()}

    member_works: Dict[str, Dict[str, str]] = defaultdict(dict)
    for rec in data.catalogue:
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            wid = work_key((work.get("ids") or {}).get("openalex"))
            w = works.get(wid)
            if w and topic_key(w.get("primary_topic")):
                member_works[rec["yok_id"]][wid] = names.get(topic_key(w["primary_topic"]))
    lift_rows = area_topic_lift(member_works, labelled, per_area)
    pd.DataFrame(lift_rows).to_csv(out / "area_topic_lift.csv", index=False)

    em = emerging(data, works)
    em.to_csv(out / "emerging.csv", index=False)
    summary["emerging_last5_share_pct"] = {
        k: round(100 * em.loc[em["year"] >= data.ref_year - 5, k].sum() /
                 max(1, em.loc[em["year"] >= data.ref_year - 5, "works"].sum()), 1) for k in EMERGING}
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    summary["coauthor_area_overlap"] = coauthor_area_overlap(core, labelled)
    (out / "topics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
