"""Robustness grid and bootstrap (editor's comment 5) on a small invented catalogue."""
import gzip
import hashlib
import io
import json

import networkx as nx

from mbt import dataset, network, robustness, snapshot


def _person(yok_id, works):
    return snapshot.clean_record({
        "_id": yok_id, "ids": {"yok_id": yok_id, "openalex_author_key": f"A{yok_id}"},
        "personal": {"full_name": f"PERSON {yok_id}", "title": "PROFESÖR"},  # noqa
        "affiliation": {"yok": {"university": f"UNI {int(yok_id) % 2}", "faculty": "F", "department": "D"}},
        "bio": {"total_score": 300, "last5_score": 50, "bio_ratio_pct": 40.0}, "yok_profile": {}, "works": works,
    }, True)


def _w(year, title, source, oa=None, type_="article"):
    return {"year": year, "title": title, "type": type_, "source": source, "ids": {"openalex": oa} if oa else {}}


def _f(kind="article", bio=True):
    return {"bio": bio, "kind": kind, "excluded": False, "quartile": None}


def _auth(*keys):
    return [{"author": {"id": f"https://openalex.org/A{k}"}, "institutions": [{"country_code": "TR"}]} for k in keys]


def _data(tmp_path):
    works = {
        # 11-12: both list it, found in OpenAlex (2 authors)
        "11": [(_w(2022, "Joint genome paper", "both", "W100"), _f())],
        "12": [(_w(2022, "Joint genome paper", "both", "W100"), _f())],
        # 13-14: only OpenAlex links them (14 does not list it), 2010
        "13": [(_w(2010, "Old network paper", "openalex", "W200"), _f())],
        # 14-15: a YOK-only proceedings paper both list
        "14": [(_w(2023, "Workshop protein talk", "yok", type_="proceedings"), _f("proceedings"))],
        "15": [(_w(2023, "Workshop protein talk", "yok", type_="proceedings"), _f("proceedings")),
               (_w(2021, "Consortium cohort study", "both", "W400"), _f(bio=False))],
        # 15-16: a 25-author consortium article, not bioinformatics
        "16": [(_w(2021, "Consortium cohort study", "both", "W400"), _f(bio=False))],
    }
    recs, flags = [], {}
    for yid, rows in works.items():
        recs.append(_person(yid, [w for w, _ in rows]))
        flags[yid] = [f for _, f in rows]
    oa_works = [{"id": "https://openalex.org/W100", "authorships": _auth(11, 12)},
                {"id": "https://openalex.org/W200", "authorships": _auth(13, 14)},
                {"id": "https://openalex.org/W400", "authorships": _auth(15, 16, *range(900, 923))}]
    snap = tmp_path / "snapshots" / "t"
    snapshot.write_snapshot(recs, snap, {"label": "t", "scoring_config": {"min_score": 200}})
    derived = tmp_path / "derived" / "t"
    derived.mkdir(parents=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for k in sorted(flags):
            gz.write(json.dumps({"yok_id": k, "flags": flags[k], "scored": True}).encode() + b"\n")
    (derived / "work_flags.jsonl.gz").write_bytes(raw.getvalue())
    (derived / "work_flags.manifest.json").write_text(json.dumps(
        {"ref_year": 2026, "work_flags_sha256": hashlib.sha256(raw.getvalue()).hexdigest()}))
    oa = tmp_path / "openalex" / "works" / "t"
    oa.mkdir(parents=True)
    with gzip.open(oa / "batch.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"requested": [], "works": oa_works}, fh)
    return dataset.load(snap, derived, oa)


def _edges(g):
    return {tuple(sorted(e)) for e in g.edges()}


def test_default_configuration_is_the_papers_network(tmp_path):
    data = _data(tmp_path)
    paper = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    default = robustness.build(data, robustness.grid_works(data, "both"))
    assert _edges(default) == _edges(paper) == {("11", "12"), ("13", "14"), ("14", "15"), ("15", "16")}
    assert set(default.nodes) == set(paper.nodes)


def test_sources_types_window_and_large_teams(tmp_path):
    data = _data(tmp_path)
    yok, oa = robustness.grid_works(data, "yok"), robustness.grid_works(data, "openalex")
    assert _edges(robustness.build(data, yok)) == {("11", "12"), ("14", "15"), ("15", "16")}
    assert _edges(robustness.build(data, oa)) == {("11", "12"), ("13", "14"), ("15", "16")}
    both = robustness.grid_works(data, "both")
    assert ("14", "15") not in _edges(robustness.build(data, both, types="article"))
    assert _edges(robustness.build(data, both, types="bio")) == {("11", "12"), ("13", "14"), ("14", "15")}
    assert ("13", "14") not in _edges(robustness.build(data, both, window="last10"))
    assert ("15", "16") not in _edges(robustness.build(data, both, large_teams="dropped"))
    # the author count comes from OpenAlex even when the link itself comes from the YOK lists
    assert ("15", "16") not in _edges(robustness.build(data, yok, large_teams="dropped"))


def test_grid_has_36_configurations_and_one_default(tmp_path):
    table = robustness.grid(_data(tmp_path))
    assert len(table) == 36 and int(table["default"].sum()) == 1
    row = table[table["default"] == 1].iloc[0]
    assert row["edges"] == 4 and row["members"] == 6
    assert len(table.drop_duplicates(["source", "types", "window", "large_teams"])) == 36


def test_measures_match_the_network_module():
    g = nx.barbell_graph(6, 2)
    for v in g:
        g.nodes[v].update(university=f"U{v % 3}", region="R", culture="C")
    nx.set_edge_attributes(g, 1, "weight")
    g.add_node("lonely", university="U9", region="R", culture="C")
    m = robustness.measures(g)
    d = network.describe(g)
    assert (m["edges"], m["lcc_share_pct"], m["clustering"]) == (d["edges"], d["lcc_share_pct"], d["avg_clustering"])
    assert m["isolates_pct"] == round(100 / g.number_of_nodes(), 1) and m["components_size2plus"] == 1
    assert m["same_region_obs_pct"] == 100.0 and m["max_kcore"] == 5


def test_bootstrap_is_seeded_and_removes_the_right_share():
    g = nx.connected_watts_strogatz_graph(60, 4, 0.2, seed=1)
    for v in g:
        g.nodes[v].update(university=f"U{v % 4}", region=f"R{v % 2}", culture="C")
    nx.set_edge_attributes(g, 1, "weight")
    a = robustness.bootstrap(g, n_boot=20)
    assert a.equals(robustness.bootstrap(g, n_boot=20))
    edges = a[a["measure"] == "edges"].set_index("perturbation")
    assert edges.loc["edges_minus_20pct", "median"] == g.number_of_edges() - round(0.2 * g.number_of_edges())
    assert edges.loc["edges_minus_10pct", "median"] == g.number_of_edges() - round(0.1 * g.number_of_edges())
    assert edges.loc["members_minus_10pct", "high95"] < g.number_of_edges()
    assert set(a["perturbation"]) == {p for p, _, _ in robustness.PERTURBATIONS}


def test_run_writes_aggregates_only(tmp_path):
    data = _data(tmp_path)
    summary = robustness.run(data, tmp_path / "robustness", n_boot=5)
    assert summary["configurations"] == 36 and summary["grid_ranges"]["edges"]["default"] == 4.0
    names = {p.name for p in (tmp_path / "robustness").iterdir()}
    assert names == {"grid.csv", "bootstrap.csv", "robustness.json"}
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "robustness").iterdir())
    assert "PERSON" not in text and "A11" not in text
