"""Section "University network": within/between-university collaboration, gravity model, backbone.

Two university-level views:
- ``member``: researcher-network ties aggregated by the members' YOK universities (the 99
  catalogue universities), used for the within/between split and the gravity model;
- ``map``: Turkish OpenAlex institutions that co-occur on the catalogue's bioinformatics
  works (also institutions without catalogue members), used for the national map.

Coordinates come from OpenAlex institution records. A YOK university is located at the
OpenAlex institution most often listed among its members' affiliations whose city matches
the reference table; otherwise at the centroid of OpenAlex institutions in its city.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import institutions as inst_ref
from . import network
from .dataset import Data
from .openalex import institution_key, load_works


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _geo(rec: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    geo = rec.get("geo") or {}
    lat, lon = geo.get("latitude"), geo.get("longitude")
    return (float(lat), float(lon)) if lat is not None and lon is not None else None


def _in_city(rec: Dict[str, Any], city: str) -> bool:
    geo = rec.get("geo") or {}
    want = inst_ref.fold(city)
    return want in {inst_ref.fold(geo.get("city") or ""), inst_ref.fold(geo.get("region") or "")}


def locate_universities(data: Data, oa_inst: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    members = defaultdict(list)
    for rec in data.catalogue:
        uni = ((rec.get("affiliation") or {}).get("yok") or {}).get("university", "").strip()
        members[uni].append(rec)
    city_points = defaultdict(list)
    for rec in oa_inst.values():
        point = _geo(rec)
        if point and rec.get("country_code") == "TR":
            geo = rec.get("geo") or {}
            for name in {geo.get("city"), geo.get("region")}:
                if name:
                    city_points[inst_ref.fold(name)].append(point)
    rows = []
    for uni, recs in sorted(members.items()):
        ref = inst_ref.lookup(uni) or {}
        city = ref.get("city", "")
        counts = Counter()
        for rec in recs:
            for i in (((rec.get("affiliation") or {}).get("openalex") or {}).get("institutions") or []):
                key = institution_key(i.get("id"))
                if key and i.get("country_code") == "TR":
                    counts[key] += 1
        chosen, method, point = "", "", None
        for key, _ in counts.most_common():
            rec = oa_inst.get(key)
            if rec and _geo(rec) and city and _in_city(rec, city):
                chosen, method, point = key, "institution", _geo(rec)
                break
        if point is None and city_points.get(inst_ref.fold(city)):
            pts = np.array(city_points[inst_ref.fold(city)])
            point, method = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))), "city_centroid"
        rows.append({"university": uni, "members": len(recs), "city": city, "region": ref.get("region", ""),
                     "uni_type": ref.get("type_en", ""), "founded": ref.get("founded", ""),
                     "openalex_institution": chosen, "located_by": method or "unlocated",
                     "lat": point[0] if point else None, "lon": point[1] if point else None})
    return pd.DataFrame(rows)


def university_ties(core: nx.Graph) -> Tuple[Counter, int, int]:
    """(between-university tie weights by sorted pair, within weight, total weight)."""
    between, within, total = Counter(), 0, 0
    for a, b, d in core.edges(data=True):
        ua, ub, w = core.nodes[a]["university"], core.nodes[b]["university"], d.get("weight", 1)
        total += w
        if ua == ub:
            within += w
        else:
            between[tuple(sorted((ua, ub)))] += w
    return between, within, total


def gravity(unis: pd.DataFrame, between: Counter) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Gravity model over all pairs of located catalogue universities.

    Primary: Poisson pseudo-maximum likelihood (PPML) on tie counts with heteroskedasticity-
    robust errors, the standard estimator for gravity equations with many zeros. Secondary:
    logit on whether a pair has any tie.
    """
    import statsmodels.api as sm

    u = unis.dropna(subset=["lat", "lon"]).set_index("university")
    rows = []
    for a, b in itertools.combinations(sorted(u.index), 2):
        ra, rb = u.loc[a], u.loc[b]
        dist = haversine_km((ra.lat, ra.lon), (rb.lat, rb.lon))
        same_city = ra.city == rb.city and bool(ra.city)
        types = {ra.uni_type, rb.uni_type}
        rows.append({"y": between.get((a, b), 0),
                     "log_mass": math.log(ra.members) + math.log(rb.members),
                     "log_distance": math.log1p(dist),
                     "same_city": int(same_city),
                     "same_region_other_city": int((ra.region == rb.region) and not same_city),
                     "both_foundation": int(types == {"foundation"}),
                     "mixed_type": int(len(types) == 2)})
    df = pd.DataFrame(rows)
    if len(u) < 5 or not (df["y"] > 0).any():
        return pd.DataFrame(columns=["model", "term", "coef", "ratio", "ratio_low", "ratio_high", "p"]), {"pairs": len(df), "skipped": True}
    x = sm.add_constant(df[["log_mass", "log_distance", "same_city", "same_region_other_city",
                            "both_foundation", "mixed_type"]])
    ppml = sm.GLM(df["y"], x, family=sm.families.Poisson()).fit(cov_type="HC1")
    logit = sm.Logit((df["y"] > 0).astype(int), x).fit(disp=0, maxiter=200)
    tables = []
    for name, model in (("ppml", ppml), ("logit", logit)):
        ci = model.conf_int()
        t = pd.DataFrame({"model": name, "coef": model.params, "ratio": np.exp(model.params),
                          "ratio_low": np.exp(ci[0]), "ratio_high": np.exp(ci[1]), "p": model.pvalues})
        tables.append(t.rename_axis("term").reset_index())
    table = pd.concat(tables, ignore_index=True).round(4)
    summary = {"pairs": len(df), "linked_pairs": int((df["y"] > 0).sum()),
               "ppml_converged": bool(ppml.converged),
               "logit_pseudo_r2": round(float(logit.prsquared), 3),
               "logit_converged": bool(logit.mle_retvals.get("converged"))}
    return table, summary


def disparity_backbone(g: nx.Graph, alpha: float = 0.05) -> nx.Graph:
    """Serrano-Boguna-Vespignani disparity filter: keep an edge if it is significant for at
    least one endpoint at level ``alpha``."""
    keep = nx.Graph()
    keep.add_nodes_from(g.nodes(data=True))
    for u, v, d in g.edges(data=True):
        w = d.get("weight", 1)
        for node in (u, v):
            k = g.degree(node)
            s = g.degree(node, weight="weight")
            if k <= 1:
                significant = True
            else:
                p = (1 - w / s) ** (k - 1)
                significant = p < alpha
            if significant:
                keep.add_edge(u, v, **d)
                break
    return keep


def institution_map(data: Data, oa_works: Dict[str, Dict[str, Any]], oa_inst: Dict[str, Dict[str, Any]]) -> nx.Graph:
    """Turkish institutions co-listed on the catalogue's bioinformatics works."""
    works = network.work_members(data, oa_works)
    g = nx.Graph()
    for key, entry in works.items():
        if not entry["bio"] or key not in oa_works:
            continue
        ids = set()
        for auth in oa_works[key].get("authorships") or []:
            for i in auth.get("institutions") or []:
                if i.get("country_code") == "TR":
                    ids.add(institution_key(i.get("id")))
        ids.discard("")
        for i in ids:
            rec = oa_inst.get(i, {})
            if i not in g:
                g.add_node(i, name=rec.get("display_name", ""), type=rec.get("type", ""),
                           lat=(_geo(rec) or (None, None))[0], lon=(_geo(rec) or (None, None))[1], works=0)
            g.nodes[i]["works"] += 1
        for a, b in itertools.combinations(sorted(ids), 2):
            g.add_edge(a, b, weight=g[a][b]["weight"] + 1 if g.has_edge(a, b) else 1)
    return g


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    oa_inst = load_works(data.openalex_dir.parent.parent / "institutions" / data.openalex_dir.name,
                         institution_key) if data.openalex_dir else {}
    unis = locate_universities(data, oa_inst)
    unis.to_csv(out / "universities.csv", index=False)
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    between, within, total = university_ties(core)
    pd.DataFrame([{"university_a": a, "university_b": b, "weight": w} for (a, b), w in sorted(between.items())]
                 ).to_csv(out / "university_edges.csv", index=False)

    ug = nx.Graph()
    ug.add_nodes_from(unis["university"])
    for (a, b), w in between.items():
        ug.add_edge(a, b, weight=w)
    backbone = disparity_backbone(ug)
    city_ties = Counter()
    for (a, b), w in between.items():
        ca = (inst_ref.lookup(a) or {}).get("city", "?")
        cb = (inst_ref.lookup(b) or {}).get("city", "?")
        city_ties["same city" if ca == cb else "different city"] += w

    table, gsum = gravity(unis, between)
    table.to_csv(out / "gravity.csv", index=False)

    imap = institution_map(data, data.oa_works(), oa_inst)
    imap_backbone = disparity_backbone(imap)
    pd.DataFrame([{"a": a, "b": b, "weight": d["weight"], "backbone": imap_backbone.has_edge(a, b),
                   "a_lat": imap.nodes[a]["lat"], "a_lon": imap.nodes[a]["lon"],
                   "b_lat": imap.nodes[b]["lat"], "b_lon": imap.nodes[b]["lon"]}
                  for a, b, d in imap.edges(data=True)]).to_csv(out / "institution_map_edges.csv", index=False)
    pd.DataFrame([{"institution": i, **d} for i, d in imap.nodes(data=True)]).to_csv(
        out / "institution_map_nodes.csv", index=False)

    summary = {
        "within_university_tie_share_pct": round(100 * within / total, 1) if total else 0.0,
        "between_tie_same_city_pct": round(100 * city_ties["same city"] / max(1, sum(city_ties.values())), 1),
        "university_pairs_linked": len(between),
        "universities_with_external_ties": sum(1 for n in ug if ug.degree(n) > 0),
        "university_backbone_edges": backbone.number_of_edges(),
        "located": dict(Counter(unis["located_by"])),
        "gravity": gsum,
        "gravity_ratios": {f"{r.model}:{r.term}": [r.ratio, r.ratio_low, r.ratio_high, r.p] for r in table.itertuples()},
        "institution_map": {"institutions": imap.number_of_nodes(), "edges": imap.number_of_edges(),
                            "backbone_edges": imap_backbone.number_of_edges()},
    }
    (out / "universities.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
