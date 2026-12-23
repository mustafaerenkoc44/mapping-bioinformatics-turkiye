"""Robustness of the co-publication network findings (BIB revision, editor's comment 5).

Grid, 3 x 3 x 2 x 2 = 36 configurations; the paper's network is the default of each axis:
- link source: ``yok`` (works on the members' YOK lists; two members are linked when both list
  the same work, matched by folded title and year, since that is all the YOK lists give),
  ``openalex`` (works attributed to the member's OpenAlex author and found in OpenAlex; members
  linked through the OpenAlex authorships), ``both`` (default; as in ``mbt.network``);
- work types: ``article``, ``article+proceedings`` (default), ``bio`` (bioinformatics articles and
  proceedings only);
- time window: ``all`` (default) or ``last10`` (the ten years up to the reference year; works
  without a year are left out);
- large teams: works with more than ``TEAM_MAX`` authors ``kept`` (default) or ``dropped``. The author
  count comes from the work's OpenAlex record; works without one are kept.
For each configuration the core network (catalogue members only) is rebuilt and the headline
measures recomputed. The small-world sigma is computed for the grid only, against ``SW_RANDOM``
degree-preserving rewired graphs per configuration (the paper's main value uses 20; each one takes
seconds on this network).

Bootstrap: ``N_BOOT`` draws for each perturbation of the default network (a random 10% or 20% of
edges removed; a random 10% of members removed with their edges); median and 95% interval of each
measure. Counts and shares only; no member is named.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import network
from .dataset import Data, plausible_year
from .institutions import fold
from .openalex import work_key as oa_key

SOURCES = ("both", "yok", "openalex")
TYPES = ("article+proceedings", "article", "bio")
WINDOWS = ("all", "last10")
TEAMS = ("kept", "dropped")
DEFAULT = {"source": "both", "types": "article+proceedings", "window": "all", "large_teams": "kept"}
TEAM_MAX = 20
LAST_YEARS = 10
N_BOOT = 500
SW_RANDOM = 5
SEED = 20261203
PERTURBATIONS = (("edges_minus_10pct", "edges", 0.10), ("edges_minus_20pct", "edges", 0.20),
                 ("members_minus_10pct", "members", 0.10))
SAME_ATTRS = ("university", "region", "culture")
MEASURES = ("edges", "isolates_pct", "components_size2plus", "lcc_share_pct", "mean_degree", "clustering",
            "max_kcore", "modularity", "communities", "same_university_obs_pct", "same_university_exp_pct",
            "same_region_obs_pct", "same_region_exp_pct", "same_culture_obs_pct", "same_culture_exp_pct",
            "broker_betweenness_share_pct", "lcc_after_brokers_pct")


def _title_key(work: Dict[str, Any], ref_year: int) -> str:
    year = plausible_year(work.get("year"), ref_year) or 0
    return f"T:{fold(work.get('title', ''))[:200]}|{year}"


def grid_works(data: Data, source: str) -> Dict[str, Dict[str, Any]]:
    """work key -> {'members', 'kinds', 'bio', 'year', 'n_authors'} for one link source."""
    if source not in SOURCES:
        raise ValueError(f"unknown_source:{source}")
    oa = data.oa_works()
    by_author = {}
    for rec in data.catalogue:
        key = ((rec.get("ids") or {}).get("openalex_author_key") or "").strip()
        if key:
            by_author[key] = rec["yok_id"]
    works: Dict[str, Dict[str, Any]] = {}
    for rec in data.catalogue:
        for work, flag in zip(rec.get("works") or [], data.flags[rec["yok_id"]]):
            if flag["kind"] not in network.SCHOLARLY:
                continue
            src = work.get("source") or ""
            wid = oa_key((work.get("ids") or {}).get("openalex"))
            if source == "yok":
                if src not in ("yok", "both"):
                    continue
                key = _title_key(work, data.ref_year)
            elif source == "openalex":
                if src not in ("openalex", "both") or not wid or wid not in oa:
                    continue
                key = wid
            else:
                key = network.local_work_key(work, data.ref_year)
            entry = works.setdefault(key, {"members": set(), "kinds": set(), "bio": False, "oa": "",
                                           "year": plausible_year(work.get("year"), data.ref_year)})
            entry["members"].add(rec["yok_id"])
            entry["kinds"].add(flag["kind"])
            entry["bio"] = entry["bio"] or (flag["bio"] and not flag["excluded"])
            entry["oa"] = entry["oa"] or (wid if wid in oa else "")
    for entry in works.values():
        record = oa.get(entry.pop("oa") or "")
        authorships = (record or {}).get("authorships") or []
        entry["n_authors"] = len(authorships) if record else None
        if source != "yok":
            for auth in authorships:
                member = by_author.get(network.oa_key_author((auth.get("author") or {}).get("id")))
                if member:
                    entry["members"].add(member)
    return works


def build(data: Data, works: Dict[str, Dict[str, Any]], types: str = "article+proceedings",
          window: str = "all", large_teams: str = "kept") -> nx.Graph:
    """Core network of one configuration (every catalogue member is a node)."""
    if types not in TYPES or window not in WINDOWS or large_teams not in TEAMS:
        raise ValueError("unknown_configuration")
    g = network.build_graph(data, {}, "core")
    first = data.ref_year - LAST_YEARS + 1
    for entry in works.values():
        if types == "article" and "article" not in entry["kinds"]:
            continue
        if types == "bio" and not entry["bio"]:
            continue
        if window == "last10" and not (entry["year"] and first <= entry["year"] <= data.ref_year):
            continue
        if large_teams == "dropped" and entry["n_authors"] and entry["n_authors"] > TEAM_MAX:
            continue
        for a, b in itertools.combinations(sorted(entry["members"]), 2):
            if g.has_edge(a, b):
                g[a][b]["weight"] += 1
            else:
                g.add_edge(a, b, weight=1)
    return g


def measures(g: nx.Graph, seed: int = SEED) -> Dict[str, Any]:
    """Headline measures of a core network (the same definitions as ``mbt.network``)."""
    n = g.number_of_nodes()
    out: Dict[str, Any] = {"members": n, "edges": g.number_of_edges()}
    if not n:
        return out
    degrees = [d for _, d in g.degree()]
    comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
    kcore = nx.core_number(nx.Graph(g)) if g.number_of_edges() else {}
    out.update({"isolates_pct": round(100 * sum(1 for d in degrees if d == 0) / n, 1),
                "components_size2plus": sum(1 for s in comps if s >= 2),
                "lcc_share_pct": round(100 * comps[0] / n, 1),
                "mean_degree": round(float(np.mean(degrees)), 2),
                "clustering": round(nx.average_clustering(g), 3),
                "max_kcore": max(kcore.values()) if kcore else 0})
    linked = g.subgraph([v for v in g if g.degree(v) > 0]).copy()
    if linked.number_of_edges() == 0:
        return out
    for attr in SAME_ATTRS:
        obs, exp = network.expected_same(linked, attr)
        out[f"same_{attr}_obs_pct"] = round(100 * obs, 1)
        out[f"same_{attr}_exp_pct"] = round(100 * exp, 1)
    communities = nx.community.louvain_communities(linked, weight="weight", seed=seed)
    out["communities"] = len(communities)
    out["modularity"] = round(nx.community.modularity(linked, communities, weight="weight"), 3)
    _, brokers = network.broker_profile(g)
    out["broker_betweenness_share_pct"] = brokers["betweenness_share_of_brokers_pct"]
    out["lcc_after_brokers_pct"] = brokers["lcc_after_removing_brokers_pct_of_before"]
    return out


def configurations() -> Iterable[Dict[str, str]]:
    for source, types, window, teams in itertools.product(SOURCES, TYPES, WINDOWS, TEAMS):
        yield {"source": source, "types": types, "window": window, "large_teams": teams}


def grid(data: Data, with_small_world: bool = True) -> pd.DataFrame:
    rows = []
    by_source = {s: grid_works(data, s) for s in SOURCES}
    for config in configurations():
        works = by_source[config["source"]]
        g = build(data, works, config["types"], config["window"], config["large_teams"])
        row = {**config, "default": int(config == DEFAULT), **measures(g)}
        if with_small_world:
            row["small_world_sigma"] = ((network.small_world(g, n_random=SW_RANDOM) or {}).get("sigma")
                                        if g.number_of_edges() else None)
        rows.append(row)
    return pd.DataFrame(rows)


def perturb(g: nx.Graph, kind: str, share: float, rng: np.random.Generator) -> nx.Graph:
    h = g.copy()
    if kind == "edges":
        edges = sorted(h.edges(), key=lambda e: (str(e[0]), str(e[1])))
        k = int(round(share * len(edges)))
        drop = rng.choice(len(edges), size=k, replace=False) if k else []
        h.remove_edges_from([edges[i] for i in drop])
    elif kind == "members":
        nodes = sorted(h.nodes(), key=str)
        k = int(round(share * len(nodes)))
        drop = rng.choice(len(nodes), size=k, replace=False) if k else []
        h.remove_nodes_from([nodes[i] for i in drop])
    else:
        raise ValueError(f"unknown_perturbation:{kind}")
    return h


def bootstrap(g: nx.Graph, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Median and 95% interval of each measure under each perturbation of ``g``."""
    base = measures(g)
    rows = []
    for name, kind, share in PERTURBATIONS:
        rng = np.random.default_rng([seed, PERTURBATIONS.index((name, kind, share))])
        draws = pd.DataFrame([measures(perturb(g, kind, share, rng)) for _ in range(n_boot)])
        for m in MEASURES:
            if m not in draws:
                continue
            values = draws[m].dropna().astype(float)
            if values.empty:
                continue
            rows.append({"perturbation": name, "measure": m, "baseline": base.get(m), "draws": int(len(values)),
                         "median": round(float(values.median()), 3),
                         "low95": round(float(values.quantile(0.025)), 3),
                         "high95": round(float(values.quantile(0.975)), 3)})
    return pd.DataFrame(rows)


def _ranges(table: pd.DataFrame) -> Dict[str, Dict[str, Optional[float]]]:
    out = {}
    for m in list(MEASURES) + ["small_world_sigma"]:
        if m not in table:
            continue
        values = table[m].dropna().astype(float)
        default = table.loc[table["default"] == 1, m]
        out[m] = {"default": None if default.empty or pd.isna(default.iloc[0]) else float(default.iloc[0]),
                  "min": round(float(values.min()), 3) if len(values) else None,
                  "max": round(float(values.max()), 3) if len(values) else None}
    return out


def _homophily_holds(table: pd.DataFrame) -> Dict[str, Any]:
    out = {}
    for attr in SAME_ATTRS:
        obs, exp = f"same_{attr}_obs_pct", f"same_{attr}_exp_pct"
        if obs in table and exp in table:
            ok = table.dropna(subset=[obs, exp])
            out[f"same_{attr}_above_expected"] = f"{int((ok[obs] > ok[exp]).sum())}/{len(ok)}"
    return out


def run(data: Data, out: Path, n_boot: int = N_BOOT, with_small_world: bool = True) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    table = grid(data, with_small_world=with_small_world)
    table.to_csv(out / "grid.csv", index=False)
    default = build(data, grid_works(data, "both"))
    boot = bootstrap(default, n_boot=n_boot)
    boot.to_csv(out / "bootstrap.csv", index=False)
    summary: Dict[str, Any] = {
        "configurations": int(len(table)), "team_max_authors": TEAM_MAX, "last_years": LAST_YEARS,
        "grid_ranges": _ranges(table), "grid_homophily": _homophily_holds(table),
        "bootstrap_draws": n_boot,
        "bootstrap": {p: {r["measure"]: [r["median"], r["low95"], r["high95"]]
                          for r in boot[boot["perturbation"] == p].to_dict("records")}
                      for p, _, _ in PERTURBATIONS} if len(boot) else {},
    }
    (out / "robustness.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
