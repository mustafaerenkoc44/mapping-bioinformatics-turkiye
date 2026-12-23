"""Additional checks of the interpretation (BIB revision, 23 December 2026; Supplementary Methods, same title).

Five statements of the paper depend on a comparison that the main modules do not make:

A. ``outside_layers``   the outside co-authors were added in one order (Turkish-affiliated, then all others). Here each
                        group is also added alone, so that the order does not decide which one seems to connect more.
B. ``label_overlap``    co-publishers share works, and shared works give them shared labels. The two OpenAlex-based
                        labelings of ``mbt.oa_areas`` are rebuilt without any work that two or more members share.
C. ``similar_pairs``    the share of similar but unconnected pairs at different universities, beside the same share for
                        all unconnected pairs.
D. ``random_ties``      the components left if every similar pair were tied, beside the same number of random ties.
E. ``after_doctorate``  the international share of members with a foreign and a domestic doctorate, counted again
                        from works published after the doctorate only.

    python -m mbt.checks --snapshot DIR --derived DIR --openalex DIR --out results/<label>/checks

Aggregates only (``checks.json``); no member or pair is listed.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from . import dataset, layers, network, oa_areas, topics
from .dataset import Data, bio_works, phd_entry, plausible_year
from .indicators import work_countries
from .openalex import work_key

OUTSIDE = {"core": frozenset(), "core+tr": frozenset({"tr"}), "core+foreign": frozenset({"foreign"}),
           "core+foreign+unknown": frozenset({"foreign", "unknown"}),
           "core+all": frozenset({"tr", "foreign", "unknown"})}
AFTER_YEARS = (None, 0, 2)
RANDOM_DRAWS = 200
SEED = 20261223


def shared_works(works: Dict[str, Dict[str, Any]]) -> Set[str]:
    return {k for k, e in works.items() if len(e["members"]) > 1}


def layer(data: Data, works: Dict[str, Dict[str, Any]], kinds: FrozenSet[str]) -> Dict[str, Any]:
    """Members in the largest component when outside co-authors of the given affiliation kinds are added."""
    g = nx.Graph()
    g.add_nodes_from((r["yok_id"] for r in data.catalogue), core=True)
    for entry in works.values():
        nodes = set(entry["members"])
        for author, kind in entry["external"].items():
            if kind in kinds:
                nodes.add(author)
                if author not in g:
                    g.add_node(author, core=False)
        ordered = sorted(nodes)
        g.add_edges_from((ordered[0], b) for b in ordered[1:])      # enough for connectivity
    components, largest = network.core_component_count(g)
    n = len(data.catalogue)
    return {"outside_authors": g.number_of_nodes() - n, "components": components, "members_in_largest": largest,
            "share_pct": round(100 * largest / n, 1) if n else None}


def member_topics(data: Data, skip: Set[str]) -> Tuple[Dict[str, Counter], Dict[str, str]]:
    """Member -> topic counts (as in ``oa_areas.member_topics``) without the works in ``skip``; topic -> subfield."""
    oa = data.oa_works()
    counts: Dict[str, Counter] = {}
    subfield: Dict[str, str] = {}
    for rec in data.catalogue:
        c: Counter = Counter()
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            if network.local_work_key(work, data.ref_year) in skip:
                continue
            topic = (oa.get(work_key((work.get("ids") or {}).get("openalex"))) or {}).get("primary_topic") or {}
            key = topics.topic_key(topic)
            if key:
                c[key] += 1
                subfield[key] = (topic.get("subfield") or {}).get("display_name") or ""
        if c:
            counts[rec["yok_id"]] = c
    return counts, subfield


def label_overlap(data: Data, core: nx.Graph, skip: Set[str], table: Dict[str, Set[str]]) -> Dict[str, Any]:
    counts, subfield = member_topics(data, skip)
    out: Dict[str, Any] = {}
    for name, labels in (("native", oa_areas.native_labels(counts, subfield)),
                         ("mapped", oa_areas.mapped_labels(counts, table))):
        labelled = {k: v for k, v in labels.items() if v}
        out[name] = {"members": len(labelled), **topics.coauthor_area_overlap(core, labelled)}
    return out


def similar_pairs(data: Data, core: nx.Graph, skip: Set[str], top: float = 0.05,
                  draws: int = RANDOM_DRAWS) -> Dict[str, Any]:
    """C and D: base rates for the most similar ``top`` share of pairs that never published together."""
    ids, vectors = layers.topic_vectors(data, skip)
    if len(ids) < 3:
        return {"members_with_topics": len(ids)}
    university = data.people().set_index("yok_id")["university"]
    pairs = list(itertools.combinations(ids, 2))
    i, j = np.triu_indices(len(ids), 1)
    similarity = (vectors @ vectors.T)[i, j]
    threshold = float(np.quantile(similarity, 1 - top))
    free = [p for p in pairs if not core.has_edge(*p)]
    missed = [p for p, s in zip(pairs, similarity) if s >= threshold and not core.has_edge(*p)]
    cross = lambda ps: round(100 * sum(university[a] != university[b] for a, b in ps) / len(ps), 1) if ps else None  # noqa: E731

    def components(extra: List[Tuple[str, str]]) -> int:
        g = nx.Graph(core.edges())
        g.add_nodes_from(core)
        g.add_edges_from(extra)
        return nx.number_connected_components(g)

    rng = np.random.default_rng(SEED)
    random = [components([free[k] for k in rng.choice(len(free), len(missed), replace=False)])
              for _ in range(draws)] if missed else []
    return {"members_with_topics": len(ids), "pairs": len(pairs), "unconnected_pairs": len(free),
            "similar_unconnected_pairs": len(missed), "cross_university_similar_pct": cross(missed),
            "cross_university_unconnected_pct": cross(free),
            "components_now": components([]), "components_with_similar_pairs": components(missed),
            "components_with_random_ties": {"draws": len(random), "mean": round(float(np.mean(random)), 1),
                                            "min": min(random), "max": max(random)} if random else None}


def international_share(data: Data, rec: Dict[str, Any], after: Optional[int]) -> Optional[float]:
    """Share of a member's bioinformatics works with an affiliation abroad; ``after`` counts years from the doctorate."""
    oa = data.oa_works()
    end = (phd_entry(rec) or {}).get("end_year")
    seen = []
    for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
        found = oa.get(work_key((work.get("ids") or {}).get("openalex")))
        countries = work_countries(found) if found else None
        if not countries:
            continue
        if after is not None:
            year = plausible_year(work.get("year"), data.ref_year)
            if not (end and year and year > end + after):
                continue
        seen.append(bool(countries - {"TR"}))
    return float(np.mean(seen)) if seen else None


def after_doctorate(data: Data) -> Dict[str, Any]:
    from scipy.stats import mannwhitneyu

    out = {}
    for after in AFTER_YEARS:
        share: Dict[str, List[float]] = {"abroad": [], "domestic": []}
        for rec in data.catalogue:
            phd = phd_entry(rec)
            value = international_share(data, rec, after) if phd else None
            if value is not None:
                share["domestic" if phd["in_turkiye"] else "abroad"].append(value)
        row: Dict[str, Any] = {}
        for group, values in share.items():
            row[f"{group}_n"] = len(values)
            row[f"{group}_mean_pct"] = round(100 * float(np.mean(values)), 1) if values else None
        if all(share.values()):
            row["mannwhitney_p"] = float(mannwhitneyu(share["abroad"], share["domestic"]).pvalue)
        out["all_works" if after is None else f"more_than_{after}_years_after"] = row
    return out


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    if not data.oa_works():
        raise SystemExit("mbt.checks needs the OpenAlex works of the snapshot (--openalex data/openalex/works/<label>)")
    works = network.work_members(data, data.oa_works())
    core = network.build_graph(data, works, "core")
    shared = shared_works(works)
    allowed = {a for r in data.catalogue for a in topics.areas_of(r)}
    table = oa_areas.majority_map(oa_areas.read_labellers(), allowed)
    summary = {
        "members": len(data.catalogue), "ties": core.number_of_edges(), "shared_works": len(shared),
        "outside_layers": {name: layer(data, works, kinds) for name, kinds in OUTSIDE.items()},
        "label_overlap": {"all_works": label_overlap(data, core, set(), table),
                          "without_shared_works": label_overlap(data, core, shared, table)},
        "similar_pairs": similar_pairs(data, core, shared),
        "after_doctorate": after_doctorate(data),
    }
    (out / "checks.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                     newline="\n")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("snapshot", "derived", "openalex", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    args = ap.parse_args(argv)
    data = dataset.load(args.snapshot.expanduser(), args.derived.expanduser(), args.openalex.expanduser())
    print(json.dumps(run(data, args.out.expanduser()), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
