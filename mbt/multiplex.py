"""Extended collaboration network (BIB revision, editor's comment 4).

The main network links members who co-published (the "co-publication network"). Here four more kinds
of tie are added, each a layer between catalogue members:

* ``project``    a joint YOK project: one member's name is in the other's project author list
                 (``mbt.layers.project_graph``);
* ``funding``    a shared OpenAlex award (grant) on the members' own OpenAlex works. Only specific awards
                 count: held by at most ``MAX_AWARD_MEMBERS`` members, with at most ``MAX_AWARD_OUTPUTS``
                 funded works in OpenAlex as a whole, and an id that names a project rather than a programme
                 (``generic_award_id``). Without these rules, scholarship and programme codes (TUBITAK 2210-C,
                 2211, "1001"), infrastructure contracts and centre grants, acknowledged by many unrelated
                 researchers, made most of the layer (Step 126);
* ``advisor``    a confirmed doctoral advisor-student link from YOK supervised theses (``mbt.training``);
* ``coadvisor``  the same thesis listed by two members (same student name and year, titles at least
                 ``COADVISOR_TITLE_SIM`` alike): advisor and co-advisor.

The extended network is the union of all layers. Each tie adds 1 to the edge weight per co-published
work, project, shared award and thesis. The headline measures of the co-publication network
(``mbt.robustness.measures``: components, clustering, k-core, communities and modularity, same-university/
region/culture shares against expectation, brokers) and the small-world sigma are recomputed for the
co-publication network, for each added layer on its own and for the full union. Pair lists stay on the server.

    python -m mbt.multiplex fetch --snapshot S --derived D --openalex O --cache data/openalex/awards
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd

from . import network, robustness
from .dataset import Data
from .institutions import fold
from .layers import project_graph
from .openalex import work_key
from .training import advisor_links, title_similarity

LAYERS = ("copub", "project", "funding", "advisor", "coadvisor")
MAX_AWARD_MEMBERS = 10
MAX_AWARD_OUTPUTS = 20
# Programme numbers of TUBITAK (research support 1001-3501, BIDEB scholarships 22xx) and similar schemes: an
# award id made only of such a number (and years) names a programme or scholarship, not a project.
PROGRAMME_CODES = {"1001", "1002", "1003", "1004", "1005", "1007", "1501", "1505", "1507", "1511", "1512",
                   "2209", "2210", "2211", "2214", "2216", "2218", "2219", "2221", "2232", "2236", "2244", "2247",
                   "3001", "3501", "4003"}
GENERIC_WORDS = re.compile(r"YLSY|GEBIP|BAGEP|ECCB|100\s*/\s*2000")
TUBITAK_PROJECT = re.compile(r"\d{3}\s?[A-Z]{1,2}\s?\d{3}")
COADVISOR_TITLE_SIM = 0.8
AWARD_BATCH = 50
API = "https://api.openalex.org/works"
AWARDS_API = "https://api.openalex.org/awards"

Pair = Tuple[str, str]


def _pair(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


# ----------------------------------------------------------------------------- layers
def project_pairs(data: Data) -> Counter:
    g, _ = project_graph(data)
    return Counter({_pair(a, b): int(d.get("weight", 1)) for a, b, d in g.edges(data=True)})


def advisor_pairs(data: Data) -> Counter:
    members = {r["yok_id"] for r in data.catalogue}
    out = Counter()
    for link in advisor_links(data.records):
        if link["advisor"] in members and link["student"] in members:
            out[_pair(link["advisor"], link["student"])] += 1
    return out


def coadvisor_pairs(records: Iterable[Dict[str, Any]]) -> Counter:
    """Two members listing the same thesis: same folded student name and year, similar titles."""
    groups: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for rec in records:
        for th in rec.get("supervised_theses") or []:
            student = fold(th.get("student_name") or "")
            if student:
                groups[(student, str(th.get("year") or ""))].append((rec["yok_id"], th.get("title") or ""))
    out = Counter()
    for entries in groups.values():
        for (a, ta), (b, tb) in itertools.combinations(entries, 2):
            if a != b and title_similarity(ta, tb) >= COADVISOR_TITLE_SIM:
                out[_pair(a, b)] += 1
    return out


def member_works(data: Data) -> Dict[str, Set[str]]:
    """Member -> the OpenAlex work ids of their snapshot works."""
    out: Dict[str, Set[str]] = {}
    for rec in data.catalogue:
        keys = {work_key((w.get("ids") or {}).get("openalex")) for w in rec.get("works") or []}
        out[rec["yok_id"]] = {k for k in keys if k}
    return out


def generic_award_id(text: Optional[str]) -> bool:
    """True when an award id names a programme, scholarship or year rather than a project."""
    t = (text or "").upper()
    if TUBITAK_PROJECT.search(t):
        return False
    if GENERIC_WORDS.search(t):
        return True
    groups = re.findall(r"\d+", t)
    # years and one- or two-digit parts (call or lot numbers) do not identify a project
    rest = [g for g in groups if len(g) > 2 and not (len(g) == 4 and g[:2] in ("19", "20"))]
    return not rest or all(g in PROGRAMME_CODES for g in rest)


def specific_award(detail: Optional[Dict[str, Any]], max_outputs: int = MAX_AWARD_OUTPUTS) -> bool:
    outputs = (detail or {}).get("outputs")
    return outputs is not None and outputs <= max_outputs and not generic_award_id((detail or {}).get("award_id"))


def award_holders(works_of: Dict[str, Set[str]], awards: Dict[str, List[str]]) -> Dict[str, Set[str]]:
    holders: Dict[str, Set[str]] = defaultdict(set)
    for member, works in works_of.items():
        for w in works:
            for award in awards.get(w) or []:
                holders[award].add(member)
    return holders


def shared_awards(works_of: Dict[str, Set[str]], awards: Dict[str, List[str]],
                  max_members: int = MAX_AWARD_MEMBERS) -> Set[str]:
    return {a for a, m in award_holders(works_of, awards).items() if 2 <= len(m) <= max_members}


def funding_pairs(works_of: Dict[str, Set[str]], awards: Dict[str, List[str]],
                  details: Optional[Dict[str, Dict[str, Any]]] = None,
                  max_members: int = MAX_AWARD_MEMBERS) -> Tuple[Counter, Dict[str, int]]:
    """Member pairs sharing an award; with ``details`` only specific awards (``specific_award``) count."""
    holders = award_holders(works_of, awards)
    out = Counter()
    kept = generic = not_specific = no_details = 0
    for award, members in holders.items():
        if len(members) < 2:
            continue
        if len(members) > max_members:
            generic += 1
            continue
        if details is not None:
            if award not in details:
                no_details += 1
                continue
            if not specific_award(details[award]):
                not_specific += 1
                continue
        kept += 1
        for a, b in itertools.combinations(sorted(members), 2):
            out[_pair(a, b)] += 1
    info = {"awards": len(holders), "awards_shared": kept, "awards_left_out_generic": generic}
    if details is not None:
        info.update(awards_left_out_not_specific=not_specific, awards_without_details=no_details)
    return out, info


# ----------------------------------------------------------------------------- OpenAlex awards (public data)
def fetch_awards(work_ids: Iterable[str], get: Callable[..., Any], cache: Path, label: str,
                 pause: float = 0.1, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Award ids of the given works into ``cache/<label>.json.gz`` (resumable; stops on refusal)."""
    from .recall import _get_json

    path = cache / f"{label}.json.gz"
    state = read_awards_cache(path) if path.exists() else {"done": [], "awards": {}}
    done = set(state["done"])
    todo = sorted(set(work_ids) - done)
    cache.mkdir(parents=True, exist_ok=True)
    stopped = None
    for i in range(0, len(todo), AWARD_BATCH):
        part = todo[i:i + AWARD_BATCH]
        try:
            body = _get_json(get, {"filter": "ids.openalex:" + "|".join(part), "per_page": AWARD_BATCH,
                                   "select": "id,awards"}, url=API)
        except RuntimeError as exc:
            stopped = str(exc)
            break
        for r in body.get("results") or []:
            key = work_key(r.get("id"))
            ids = sorted({str(a.get("id") or "").rsplit("/", 1)[-1] for a in r.get("awards") or []} - {""})
            if key in part and ids:
                state["awards"][key] = ids
        done.update(part)                     # works OpenAlex no longer serves under this id count as done
        if (i // AWARD_BATCH) % 20 == 19:
            _write_awards(path, done, state["awards"])
            log(f"awards: {len(done)} works")
        time.sleep(pause)
    _write_awards(path, done, state["awards"])
    return {"works": len(done), "works_with_awards": len(state["awards"]),
            "remaining": len(set(work_ids) - done), "stopped_by": stopped}


def _write_awards(path: Path, done: Set[str], awards: Dict[str, List[str]]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"done": sorted(done), "awards": awards,
                   "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, fh)
    tmp.replace(path)


def read_awards_cache(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def fetch_award_details(award_ids: Iterable[str], get: Callable[..., Any], cache: Path, label: str,
                        pause: float = 0.1) -> Dict[str, Any]:
    """Funder, award id and OpenAlex funded-works count of the given awards into ``cache/<label>_details.json.gz``."""
    from .recall import _get_json

    path = cache / f"{label}_details.json.gz"
    details = read_awards_cache(path)["details"] if path.exists() else {}
    todo = sorted(set(award_ids) - set(details))
    stopped = None
    for i in range(0, len(todo), AWARD_BATCH):
        part = todo[i:i + AWARD_BATCH]
        try:
            body = _get_json(get, {"filter": "id:" + "|".join(part), "per_page": AWARD_BATCH,
                                   "select": "id,funder,funder_award_id,funded_outputs_count,funding_type"},
                             url=AWARDS_API)
        except RuntimeError as exc:
            stopped = str(exc)
            break
        for d in body.get("results") or []:
            key = str(d.get("id") or "").rsplit("/", 1)[-1]
            if key in part:
                details[key] = {"funder": (d.get("funder") or {}).get("display_name"),
                                "award_id": d.get("funder_award_id"), "outputs": d.get("funded_outputs_count"),
                                "type": d.get("funding_type")}
        time.sleep(pause)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"details": details, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, fh)
    tmp.replace(path)
    return {"awards": len(set(award_ids)), "with_details": len(set(award_ids) & set(details)),
            "remaining": len(set(award_ids) - set(details)), "stopped_by": stopped}


def awards_path(data: Data, suffix: str = "") -> Optional[Path]:
    return (data.openalex_dir.parents[1] / "awards" / f"{data.label}{suffix}.json.gz") if data.openalex_dir else None


# ----------------------------------------------------------------------------- graphs
def add_layer(g: nx.Graph, pairs: Counter, layer: str) -> nx.Graph:
    """A copy of ``g`` with the layer's ties added (weight +count; edge attribute ``layers``)."""
    h = g.copy()
    for (a, b), n in pairs.items():
        if a not in h or b not in h:
            continue
        if h.has_edge(a, b):
            h[a][b]["weight"] = h[a][b].get("weight", 1) + n
            h[a][b]["layers"] = set(h[a][b].get("layers") or {"copub"}) | {layer}
        else:
            h.add_edge(a, b, weight=n, layers={layer})
    return h


def layer_stats(copub: Set[Pair], layers: Dict[str, Counter], members: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sets = {"copub": copub, **{k: set(v) for k, v in layers.items()}}
    rows = []
    for name, edges in sets.items():
        touched = {v for e in edges for v in e}
        rows.append({"layer": name, "edges": len(edges), "members_with_tie": len(touched),
                     "members_with_tie_pct": round(100 * len(touched) / members, 1) if members else None,
                     "also_copub_pct": round(100 * len(edges & copub) / len(edges), 1) if edges else None,
                     "new_vs_copub": len(edges - copub)})
    pairs = []
    for a, b in itertools.combinations(sets, 2):
        union = sets[a] | sets[b]
        pairs.append({"layer_a": a, "layer_b": b, "shared_edges": len(sets[a] & sets[b]),
                      "jaccard": round(len(sets[a] & sets[b]) / len(union), 3) if union else None})
    return rows, pairs


def run(data: Data, out: Path, awards: Optional[Dict[str, List[str]]] = None,
        details: Optional[Dict[str, Dict[str, Any]]] = None, with_small_world: bool = True) -> Dict[str, Any]:
    """``awards``/``details`` default to the caches beside the OpenAlex works; the funding layer needs both."""
    out.mkdir(parents=True, exist_ok=True)
    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    copub = {_pair(a, b) for a, b in core.edges()}
    layers: Dict[str, Counter] = {"project": project_pairs(data), "advisor": advisor_pairs(data),
                                  "coadvisor": coadvisor_pairs(data.catalogue)}
    funding_info: Dict[str, Any] = {"available": False}
    if awards is None and awards_path(data) and awards_path(data).exists():
        awards = read_awards_cache(awards_path(data))["awards"]
    dpath = awards_path(data, "_details")
    if details is None and dpath and dpath.exists():
        details = read_awards_cache(dpath)["details"]
    if awards is not None and details is None:
        funding_info = {"available": False, "reason": "award details not fetched (mbt.multiplex fetch)"}
    elif awards is not None:
        layers["funding"], info = funding_pairs(member_works(data), awards, details)
        funding_info = {"available": True, "works_with_awards": len(awards), "max_award_members": MAX_AWARD_MEMBERS,
                        "max_award_outputs": MAX_AWARD_OUTPUTS, **info}
        unfiltered, _ = funding_pairs(member_works(data), awards)
        funding_info["edges_without_specificity_rule"] = len(unfiltered)
    layers = {k: layers[k] for k in LAYERS if k in layers}
    graphs = {"copub": core}
    for name, pairs in layers.items():
        graphs["copub+" + name] = add_layer(core, pairs, name)
    extended = core
    for name, pairs in layers.items():
        extended = add_layer(extended, pairs, name)
    graphs["extended"] = extended
    rows = []
    for name, g in graphs.items():
        row = {"network": name, **robustness.measures(g)}
        if with_small_world and name in ("copub", "extended") and g.number_of_edges():
            row["small_world_sigma"] = (network.small_world(g, n_random=robustness.SW_RANDOM) or {}).get("sigma")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "measures.csv", index=False)
    stats_rows, overlap_rows = layer_stats(copub, layers, core.number_of_nodes())
    pd.DataFrame(stats_rows).to_csv(out / "layers.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(out / "layer_overlap.csv", index=False)
    iso = {v for v in core if core.degree(v) == 0}
    summary = {
        "members": core.number_of_nodes(), "funding": funding_info,
        "layers": {r["layer"]: {k: r[k] for k in ("edges", "members_with_tie", "also_copub_pct", "new_vs_copub")}
                   for r in stats_rows},
        "copub_isolates": len(iso),
        "copub_isolates_tied_in_extended": sum(1 for v in iso if extended.degree(v) > 0),
        "measures": {r["network"]: {k: v for k, v in r.items() if k != "network"} for r in rows},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    from .dataset import load
    from .recall import _session

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    for name in ("--snapshot", "--derived", "--openalex", "--cache"):
        f.add_argument(name, required=True, type=Path)
    args = ap.parse_args(argv)
    data = load(args.snapshot.expanduser(), args.derived.expanduser(), args.openalex.expanduser())
    works_of = member_works(data)
    ids = set().union(*works_of.values()) if data.catalogue else set()
    cache = args.cache.expanduser()
    print(json.dumps(fetch_awards(ids, _session().get, cache, data.label, log=lambda m: print(m, flush=True))))
    awards = read_awards_cache(cache / f"{data.label}.json.gz")["awards"]
    print(json.dumps({"details": fetch_award_details(shared_awards(works_of, awards), _session().get, cache,
                                                     data.label)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
