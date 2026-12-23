"""Section "Researcher collaboration network".

Co-authorship is read from the works trbio.info lists for each catalogue member
(articles and proceedings). Two members are linked by a work when both list it (same
OpenAlex id, or the same folded title and year for YOK-only works) or when one lists it and
the other appears among its OpenAlex authors. Edge weight = number of such works.

Layers (question: is the community held together by domestic or foreign links?):
- ``core``: catalogue members only;
- ``core+tr``: plus co-authors outside the catalogue with a Turkish affiliation on that work;
- ``core+all``: plus every other co-author (foreign and unknown affiliations).

Only aggregates are written; brokers are described as a group (department, rank, ...),
never by name.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .dataset import Data, plausible_year
from .institutions import fold
from .openalex import work_key as oa_key

SEED = 20261101
N_RANDOM = 20
SCHOLARLY = ("article", "proceedings")


def local_work_key(work: Dict[str, Any], ref_year: int) -> str:
    oa = oa_key(((work.get("ids") or {}).get("openalex")))
    if oa:
        return oa
    year = plausible_year(work.get("year"), ref_year) or 0
    return f"T:{fold(work.get('title', ''))[:200]}|{year}"


def authorship_kind(authorship: Dict[str, Any]) -> str:
    """'tr' if any affiliation of this authorship is in Turkiye, 'foreign' if all known ones
    are elsewhere, 'unknown' if none is given."""
    codes = {(inst or {}).get("country_code") for inst in authorship.get("institutions") or []}
    codes |= set(authorship.get("countries") or [])
    codes.discard(None)
    if "TR" in codes:
        return "tr"
    return "foreign" if codes else "unknown"


def work_members(data: Data, oa_works: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """work key -> {'members': set(yok_id), 'external': {author_id: kind}, 'bio': bool, 'year': int}."""
    by_author = {}
    for rec in data.catalogue:
        key = ((rec.get("ids") or {}).get("openalex_author_key") or "").strip()
        if key:
            by_author[key] = rec["yok_id"]
    works: Dict[str, Dict[str, Any]] = {}
    for rec in data.catalogue:
        for work, flag in zip(rec.get("works") or [], data.flags[rec["yok_id"]]):
            if flag["kind"] not in SCHOLARLY:
                continue
            key = local_work_key(work, data.ref_year)
            entry = works.setdefault(key, {"members": set(), "external": {}, "bio": False,
                                           "year": plausible_year(work.get("year"), data.ref_year)})
            entry["members"].add(rec["yok_id"])
            entry["bio"] = entry["bio"] or (flag["bio"] and not flag["excluded"])
    for key, entry in works.items():
        oa = oa_works.get(key)
        if not oa:
            continue
        for auth in oa.get("authorships") or []:
            author_id = oa_key_author((auth.get("author") or {}).get("id"))
            if not author_id:
                continue
            if author_id in by_author:
                entry["members"].add(by_author[author_id])
            else:
                entry["external"][author_id] = authorship_kind(auth)
    return works


def oa_key_author(value: Any) -> str:
    key = str(value or "").strip().rstrip("/").rsplit("/", 1)[-1]
    return key if key[:1] == "A" and key[1:].isdigit() else ""


def build_graph(data: Data, works: Dict[str, Dict[str, Any]], layer: str = "core",
                bio_only: bool = False, years: Optional[Tuple[int, int]] = None) -> nx.Graph:
    g = nx.Graph()
    people = data.people().set_index("yok_id")
    for yid in (r["yok_id"] for r in data.catalogue):
        row = people.loc[yid]
        g.add_node(yid, core=True, dept=row["dept_category"], culture=row["culture"], rank=row["rank"],
                   university=row["university"], region=row["region"], uni_type=row["uni_type"],
                   score=int(row["total_score"]))
    allowed = {"core": set(), "core+tr": {"tr"}, "core+all": {"tr", "foreign", "unknown"}}[layer]
    for entry in works.values():
        if bio_only and not entry["bio"]:
            continue
        if years and not (entry["year"] and years[0] <= entry["year"] <= years[1]):
            continue
        nodes = set(entry["members"])
        for author_id, kind in entry["external"].items():
            if kind in allowed:
                nodes.add(author_id)
                if author_id not in g:
                    g.add_node(author_id, core=False, kind=kind)
        for a, b in itertools.combinations(sorted(nodes), 2):
            if g.has_edge(a, b):
                g[a][b]["weight"] += 1
            else:
                g.add_edge(a, b, weight=1)
    return g


def core_component_count(g: nx.Graph) -> Tuple[int, int]:
    """(number of components that contain core members, core members in the largest of them)."""
    sizes = []
    for comp in nx.connected_components(g):
        n_core = sum(1 for v in comp if g.nodes[v].get("core"))
        if n_core:
            sizes.append(n_core)
    return len(sizes), max(sizes) if sizes else 0


def small_world(g: nx.Graph, seed: int = SEED, n_random: int = N_RANDOM) -> Dict[str, float]:
    """Clustering and path length of the largest component against degree-preserving
    rewired graphs (sigma > 1 suggests a small world) and Erdos-Renyi graphs."""
    lcc = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    if lcc.number_of_nodes() < 10:
        return {}
    c, l = nx.average_clustering(lcc), nx.average_shortest_path_length(lcc)
    rng = np.random.default_rng(seed)
    cr, lr, ce = [], [], []
    for _ in range(n_random):
        s = int(rng.integers(1 << 30))
        ref = nx.random_reference(lcc, niter=5, connectivity=True, seed=s)
        cr.append(nx.average_clustering(ref))
        lr.append(nx.average_shortest_path_length(ref))
        er = nx.gnm_random_graph(lcc.number_of_nodes(), lcc.number_of_edges(), seed=s)
        ce.append(nx.average_clustering(er))
    sigma = (c / np.mean(cr)) / (l / np.mean(lr)) if np.mean(cr) > 0 else float("nan")
    return {"lcc_nodes": lcc.number_of_nodes(), "clustering": round(c, 3),
            "clustering_rewired": round(float(np.mean(cr)), 3), "clustering_er": round(float(np.mean(ce)), 3),
            "path_length": round(l, 2), "path_length_rewired": round(float(np.mean(lr)), 2),
            "sigma": round(float(sigma), 2)}


def rich_club(g: nx.Graph, seed: int = SEED) -> pd.DataFrame:
    simple = nx.Graph(g)
    simple.remove_edges_from(nx.selfloop_edges(simple))
    simple.remove_nodes_from([v for v, d in simple.degree() if d == 0])
    if simple.number_of_edges() < 4:
        return pd.DataFrame(columns=["k", "phi", "phi_random", "phi_normalized"])
    raw = nx.rich_club_coefficient(simple, normalized=False)
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(N_RANDOM):
        ref = simple.copy()
        nx.double_edge_swap(ref, nswap=10 * ref.number_of_edges(), max_tries=10 ** 6,
                            seed=int(rng.integers(1 << 30)))
        rand.append(nx.rich_club_coefficient(ref, normalized=False))
    rows = []
    for k, phi in sorted(raw.items()):
        r = np.mean([x.get(k, np.nan) for x in rand])
        rows.append({"k": k, "phi": round(phi, 4), "phi_random": round(float(r), 4),
                     "phi_normalized": round(float(phi / r), 3) if r else None})
    return pd.DataFrame(rows)


def _cp_fit(g: nx.Graph) -> Tuple[float, int]:
    """Best discrete core-periphery fit (Borgatti and Everett) with degree-ordered cores.

    The ideal pattern links every core pair and no periphery pair; core-periphery pairs are
    left out. For each core size k (the k highest-degree nodes) the Pearson correlation between
    the observed and the ideal pattern is computed from edge counts; the best k is returned.
    """
    order = sorted(g.nodes(), key=lambda v: (-g.degree(v), str(v)))
    n, total = len(order), g.number_of_edges()
    core: Set[Any] = set()
    e_core = sum_deg = 0
    best = (float("-inf"), 0)
    for k, v in enumerate(order[:-2], start=1):
        e_core += sum(1 for u in g.neighbors(v) if u in core)
        core.add(v)
        sum_deg += g.degree(v)
        if k < 2:
            continue
        m = n - k
        n_cc, n_pp = k * (k - 1) / 2, m * (m - 1) / 2
        pairs = n_cc + n_pp
        e_pp = total + e_core - sum_deg
        sx, sy, sxy = e_core + e_pp, n_cc, e_core
        den = (pairs * sx - sx ** 2) * (pairs * sy - sy ** 2)
        if den <= 0:
            continue
        rho = (pairs * sxy - sx * sy) / den ** 0.5
        if rho > best[0]:
            best = (rho, k)
    return best


def core_periphery(g: nx.Graph, seed: int = SEED, n_random: int = N_RANDOM) -> Dict[str, Any]:
    """Core-periphery fit of the largest component against degree-preserving rewired graphs."""
    lcc = nx.Graph(g.subgraph(max(nx.connected_components(g), key=len)))
    lcc.remove_edges_from(nx.selfloop_edges(lcc))
    if lcc.number_of_nodes() < 10:
        return {}
    rho, k = _cp_fit(lcc)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_random):
        ref = lcc.copy()
        nx.double_edge_swap(ref, nswap=10 * ref.number_of_edges(), max_tries=10 ** 6,
                            seed=int(rng.integers(1 << 30)))
        null.append(_cp_fit(ref)[0])
    core = sorted(lcc.nodes(), key=lambda v: (-lcc.degree(v), str(v)))[:k]
    inside = lcc.subgraph(core).number_of_edges()
    return {"lcc_nodes": lcc.number_of_nodes(), "core_size": k,
            "core_share_pct": round(100 * k / lcc.number_of_nodes(), 1), "rho": round(rho, 3),
            "rho_random_mean": round(float(np.mean(null)), 3), "rho_random_max": round(float(np.max(null)), 3),
            "p_random_ge": round(float(np.mean([r >= rho for r in null])), 3), "n_random": n_random,
            "core_density": round(nx.density(lcc.subgraph(core)), 3),
            "edges_inside_core_pct": round(100 * inside / lcc.number_of_edges(), 1)}


def expected_same(g: nx.Graph, attr: str) -> Tuple[float, float]:
    """(observed share of edges joining equal attribute values, degree-weighted expectation), not rounded: the
    callers round once (Step 174)."""
    edges = list(g.edges())
    if not edges:
        return 0.0, 0.0
    obs = sum(1 for a, b in edges if g.nodes[a].get(attr) == g.nodes[b].get(attr)) / len(edges)
    stubs = Counter()
    for v, d in g.degree():
        stubs[g.nodes[v].get(attr)] += d
    total = sum(stubs.values())
    exp = sum((s / total) ** 2 for s in stubs.values()) if total else 0.0
    return obs, exp


def bridging(g: nx.Graph, ks=(1, 2, 5, 10)) -> Dict[str, Any]:
    """Largest-component share if k links joined the k next-largest components to it."""
    sizes = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
    n = g.number_of_nodes()
    out = {"lcc_share_pct": round(100 * sizes[0] / n, 1)}
    for k in ks:
        out[f"lcc_share_after_{k}_links_pct"] = round(100 * sum(sizes[:k + 1]) / n, 1)
    return out


def broker_profile(g: nx.Graph, top_fraction: float = 0.05) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Brokers = top 5% of core members by betweenness (with betweenness > 0); compared
    with all other connected members on group attributes."""
    bc = nx.betweenness_centrality(g, normalized=True)
    connected = [v for v in g if g.degree(v) > 0]
    ranked = sorted((v for v in connected if bc[v] > 0), key=lambda v: -bc[v])
    k = max(1, int(round(top_fraction * len(connected))))
    brokers = set(ranked[:k])
    rows = []
    for attr in ("culture", "dept", "rank", "uni_type", "region"):
        for group, members in (("brokers", brokers), ("others", set(connected) - brokers)):
            counts = Counter(g.nodes[v].get(attr) for v in members)
            for value, cnt in counts.items():
                rows.append({"attribute": attr, "group": group, "value": value, "n": cnt,
                             "pct": round(100 * cnt / max(1, len(members)), 1)})
    lcc = max(nx.connected_components(g), key=len)
    h = g.subgraph(lcc).copy()
    base = len(lcc)
    h.remove_nodes_from(brokers & lcc)
    after = max((len(c) for c in nx.connected_components(h)), default=0)
    summary = {"n_brokers": len(brokers), "betweenness_share_of_brokers_pct":
               round(100 * sum(bc[v] for v in brokers) / max(1e-12, sum(bc.values())), 1),
               "lcc_after_removing_brokers_pct_of_before": round(100 * after / base, 1),
               "broker_median_degree": float(np.median([g.degree(v) for v in brokers])),
               "others_median_degree": float(np.median([g.degree(v) for v in set(connected) - brokers]))}
    return pd.DataFrame(rows), summary


def _safe(fn, *args) -> Optional[float]:
    """Assortativity is undefined on tiny or uniform graphs; report None instead of failing."""
    try:
        value = float(fn(*args))
    except (ZeroDivisionError, ValueError, nx.NetworkXError):
        return None
    return None if np.isnan(value) else round(value, 3)


def describe(g: nx.Graph) -> Dict[str, Any]:
    degrees = [d for _, d in g.degree()]
    comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "density": round(nx.density(g), 4), "isolates": sum(1 for d in degrees if d == 0),
            "components": len(comps), "components_size2plus": sum(1 for s in comps if s >= 2),
            "lcc_nodes": comps[0] if comps else 0,
            "lcc_share_pct": round(100 * comps[0] / g.number_of_nodes(), 1) if comps else 0.0,
            "mean_degree": round(float(np.mean(degrees)), 2) if degrees else 0.0,
            "median_degree": float(np.median(degrees)) if degrees else 0.0,
            "max_degree": max(degrees) if degrees else 0,
            "avg_clustering": round(nx.average_clustering(g), 3)}


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    works = work_members(data, data.oa_works())
    core = build_graph(data, works, "core")
    summary: Dict[str, Any] = {"core": describe(core)}

    comp_sizes = Counter(len(c) for c in nx.connected_components(core))
    pd.DataFrame(sorted(comp_sizes.items()), columns=["size", "count"]).to_csv(out / "components.csv", index=False)
    deg = Counter(d for _, d in core.degree())
    pd.DataFrame(sorted(deg.items()), columns=["degree", "count"]).to_csv(out / "degree_distribution.csv", index=False)

    summary["small_world"] = small_world(core)
    rc = rich_club(core)
    rc.to_csv(out / "rich_club.csv", index=False)
    kcore = nx.core_number(core)
    summary["max_kcore"] = max(kcore.values()) if kcore else 0
    summary["kcore_max_size"] = sum(1 for v in kcore.values() if v == summary["max_kcore"])
    summary["core_periphery"] = core_periphery(core)
    summary["bridging"] = bridging(core)
    profile, summary["brokers"] = broker_profile(core)
    profile.to_csv(out / "broker_profile.csv", index=False)

    linked = core.subgraph([v for v in core if core.degree(v) > 0]).copy()
    homophily = {}
    for attr in ("university", "dept", "culture", "rank", "region", "uni_type"):
        obs, exp = expected_same(linked, attr)
        homophily[attr] = {"observed_same_pct": round(100 * obs, 2), "expected_same_pct": round(100 * exp, 2),
                           "assortativity": _safe(nx.attribute_assortativity_coefficient, linked, attr)}
    homophily["score"] = {"assortativity": _safe(nx.numeric_assortativity_coefficient, linked, "score")}
    homophily["degree"] = {"assortativity": _safe(nx.degree_assortativity_coefficient, linked)}
    summary["homophily"] = homophily
    communities = nx.community.louvain_communities(linked, weight="weight", seed=SEED)
    summary["louvain"] = {"communities": len(communities),
                          "modularity": round(nx.community.modularity(linked, communities, weight="weight"), 3)}

    layers = []
    for layer in ("core", "core+tr", "core+all"):
        g = core if layer == "core" else build_graph(data, works, layer)
        n_comp, biggest = core_component_count(g)
        layers.append({"layer": layer, "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
                       "components_with_core_members": n_comp, "core_members_in_largest": biggest,
                       "core_share_in_largest_pct": round(100 * biggest / len(data.catalogue), 1)})
    pd.DataFrame(layers).to_csv(out / "layers.csv", index=False)
    summary["layers"] = layers
    bio = build_graph(data, works, "core", bio_only=True)
    summary["core_bio_only"] = describe(bio)
    (out / "network.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
