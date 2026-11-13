"""Multi-layer view: funded-project layer and topic-similarity layer vs co-authorship.

- Project layer: two members share a YOK project when one's name is in the other's project
  author list. Compared with co-authorship (overlap of the two edge sets).
- Topic layer: cosine similarity of members' TF-IDF vectors over the OpenAlex primary
  topics of their bioinformatics works, leaving out works shared with another catalogue
  member (otherwise co-authors look similar merely because they share papers). How well similarity separates co-author pairs
  (AUC), and "missed collaborations": the most similar 5% of pairs without any tie, and
  how many of them would join separate network components.
Pair lists stay on the server; only counts and shares are reported.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data, bio_works
from .institutions import fold
from .openalex import work_key


def project_graph(data: Data) -> Tuple[nx.Graph, Counter]:
    names = {fold((r.get("personal") or {}).get("full_name", "")): r["yok_id"] for r in data.catalogue}
    g = nx.Graph()
    g.add_nodes_from(r["yok_id"] for r in data.catalogue)
    types = Counter()
    for rec in data.catalogue:
        for proj in (rec.get("yok_profile") or {}).get("projects") or []:
            types[(proj.get("project_type") or "").strip(" -") or "Unspecified"] += 1
            for author in proj.get("authors") or []:
                other = names.get(fold(author))
                if other and other != rec["yok_id"]:
                    a, b = sorted((rec["yok_id"], other))
                    g.add_edge(a, b, weight=g[a][b]["weight"] + 1 if g.has_edge(a, b) else 1)
    return g, types


def funder_group(project_type: str) -> str:
    """Funder group of a YOK project type.

    TUSEB (Health Institutes of Turkiye) is its own group. "Diger kamu kuruluslari
    (Yuksekogretim Kurumlari haric)" names other public bodies *excluding* universities, so it
    is checked before the university (BAP) words it contains.
    """
    t = fold(project_type)
    if "TUSEB" in t or "SAGLIK ENSTITULERI" in t:
        return "TUSEB"
    if "TUBITAK" in t:
        return "TUBITAK"
    if "HARIC" in t and "KAMU" in t:
        return "Other public"
    if "BAP" in t or "YUKSEKOGRETIM" in t or "BILIMSEL ARASTIRMA" in t:
        return "University (BAP)"
    if any(k in t for k in ("AVRUPA", "H2020", "COST", "ULUSLARARASI", "DUNYA BANKASI")):
        return "International / EU"
    if "KALKINMA" in t or "SANAYI" in t or "KAMU" in t or "RESMI" in t:
        return "Other public"
    return "Other"


def funder_members(data: Data) -> Counter:
    """Number of catalogue members with at least one project of each funder group."""
    out = Counter()
    for rec in data.catalogue:
        groups = {funder_group((p.get("project_type") or "").strip(" -"))
                  for p in (rec.get("yok_profile") or {}).get("projects") or []}
        out.update(groups)
    return out


def topic_vectors(data: Data, shared: Set[str] = frozenset()) -> Tuple[List[str], np.ndarray]:
    """TF-IDF topic vectors per member; works whose key is in ``shared`` are left out."""
    oa = data.oa_works()
    docs = {}
    for rec in data.catalogue:
        c = Counter()
        for work, _ in bio_works(rec, data.flags[rec["yok_id"]]):
            if network.local_work_key(work, data.ref_year) in shared:
                continue
            w = oa.get(work_key((work.get("ids") or {}).get("openalex")))
            t = (((w or {}).get("primary_topic") or {}).get("id") or "")
            if t:
                c[t] += 1
        if c:
            docs[rec["yok_id"]] = c
    ids = sorted(docs)
    vocab = sorted({t for c in docs.values() for t in c})
    index = {t: i for i, t in enumerate(vocab)}
    m = np.zeros((len(ids), len(vocab)))
    for r, yid in enumerate(ids):
        for t, n in docs[yid].items():
            m[r, index[t]] = n
    df = (m > 0).sum(axis=0)
    idf = np.log((1 + len(ids)) / (1 + df)) + 1
    m = m * idf
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return ids, m / np.where(norms == 0, 1, norms)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random positive outranks a random negative (ties count half)."""
    from scipy.stats import mannwhitneyu

    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    works = network.work_members(data, data.oa_works())
    core = network.build_graph(data, works, "core")
    proj, types = project_graph(data)
    groups = Counter()
    for t, n in types.items():
        groups[funder_group(t)] += n
    members = funder_members(data)
    pd.DataFrame([{"funder": g, "projects": n, "members": members.get(g, 0)} for g, n in groups.most_common()]
                 ).to_csv(out / "project_funders.csv", index=False)

    co_edges = {tuple(sorted(e)) for e in core.edges()}
    pr_edges = {tuple(sorted(e)) for e in proj.edges()}
    both = co_edges & pr_edges
    summary: Dict[str, Any] = {
        "project_ties": len(pr_edges), "coauthor_ties": len(co_edges), "both": len(both),
        "project_ties_also_coauthors_pct": round(100 * len(both) / len(pr_edges), 1) if pr_edges else None,
        "coauthor_ties_also_projects_pct": round(100 * len(both) / len(co_edges), 1) if co_edges else None,
        "jaccard": round(len(both) / len(co_edges | pr_edges), 3) if co_edges | pr_edges else None,
        "projects_by_funder": dict(groups.most_common()),
    }

    shared = {k for k, e in works.items() if len(e["members"]) >= 2}
    ids, vec = topic_vectors(data, shared)
    if len(ids) >= 3:
        sim = vec @ vec.T
        pairs = list(itertools.combinations(range(len(ids)), 2))
        s = np.array([sim[i, j] for i, j in pairs])
        linked = np.array([core.has_edge(ids[i], ids[j]) for i, j in pairs])
        threshold = float(np.quantile(s, 0.95))
        missed = [(ids[i], ids[j]) for (i, j), v, t in zip(pairs, s, linked) if v >= threshold and not t]
        comp = {v: k for k, c in enumerate(nx.connected_components(core)) for v in c}
        people = data.people().set_index("yok_id")
        cross_comp = [p for p in missed if comp[p[0]] != comp[p[1]]]
        summary["topic_similarity"] = {
            "members_with_topics": len(ids), "pairs": len(pairs),
            "auc_similarity_predicts_coauthorship": round(auc(s[linked], s[~linked]), 3),
            "top5pct_threshold": round(threshold, 3),
            "missed_pairs": len(missed),
            "missed_cross_university_pct": round(100 * np.mean([people.loc[a, "university"] != people.loc[b, "university"]
                                                                for a, b in missed]), 1) if missed else None,
            "missed_cross_city_pct": round(100 * np.mean([people.loc[a, "city"] != people.loc[b, "city"]
                                                          for a, b in missed]), 1) if missed else None,
            "missed_across_components": len(cross_comp),
            "components_before": nx.number_connected_components(core),
            "components_if_missed_realised": nx.number_connected_components(
                nx.compose(core, nx.Graph(cross_comp))),
        }
        pd.DataFrame({"similarity": np.round(s, 4), "coauthors": linked.astype(int)}).describe().to_csv(
            out / "similarity_summary.csv")
    (out / "layers.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
