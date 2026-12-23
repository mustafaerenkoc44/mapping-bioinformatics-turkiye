"""The additional checks of the interpretation, on invented data."""
import json
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from mbt import checks, dataset


def _members(*ids):
    return SimpleNamespace(catalogue=[{"yok_id": i} for i in ids])


def test_a_layer_added_alone_does_not_depend_on_the_order():
    # a-b share a Turkish outside co-author, b-c a foreign one, c-d one of unknown affiliation.
    works = {"w1": {"members": {"a"}, "external": {"x": "tr"}}, "w2": {"members": {"b"}, "external": {"x": "tr", "y": "foreign"}},
             "w3": {"members": {"c"}, "external": {"y": "foreign", "z": "unknown"}}, "w4": {"members": {"d"}, "external": {"z": "unknown"}}}
    got = {name: checks.layer(_members("a", "b", "c", "d"), works, kinds) for name, kinds in checks.OUTSIDE.items()}
    assert [got[n]["members_in_largest"] for n in ("core", "core+tr", "core+foreign", "core+foreign+unknown", "core+all")] == [1, 2, 2, 3, 4]
    assert got["core+foreign"]["components"] == 3 and got["core+all"] == {"outside_authors": 3, "components": 1,
                                                                          "members_in_largest": 4, "share_pct": 100.0}


def test_shared_works_are_those_of_two_or_more_members():
    assert checks.shared_works({"w1": {"members": {"a", "b"}}, "w2": {"members": {"a"}}}) == {"w1"}


def test_member_topics_leaves_out_the_skipped_works(synthetic):
    data = dataset.load(*synthetic)
    oa = data.oa_works()
    for key in ("W1", "W2", "W3"):
        oa.setdefault(key, {"id": key})["primary_topic"] = {"id": f"https://openalex.org/T{key}", "subfield": {"display_name": key}}
    counts, subfield = checks.member_topics(data, set())
    assert {k: sum(v.values()) for k, v in counts.items()} == {"1": 2, "2": 2}
    skipped, _ = checks.member_topics(data, {"W2"})
    assert {k: sum(v.values()) for k, v in skipped.items()} == {"1": 1, "2": 1} and set(subfield.values()) == {"W1", "W2", "W3"}


def test_similar_pairs_report_their_base_rates(monkeypatch):
    ids = ["a", "b", "c", "d"]
    vectors = np.array([[1, 0], [1, 0], [0.8, 0.6], [0, 1.0]])
    monkeypatch.setattr(checks.layers, "topic_vectors", lambda data, skip: (ids, vectors))
    data = SimpleNamespace(people=lambda: pd.DataFrame({"yok_id": ids, "university": ["U", "V", "V", "W"]}))
    core = nx.Graph([("c", "d")])
    core.add_nodes_from(ids)
    out = checks.similar_pairs(data, core, set(), top=0.1, draws=20)
    assert out["pairs"] == 6 and out["unconnected_pairs"] == 5 and out["similar_unconnected_pairs"] == 1     # a-b
    assert out["cross_university_similar_pct"] == 100.0 and out["cross_university_unconnected_pct"] == 80.0  # b-c is within V
    assert out["components_now"] == 3 and out["components_with_similar_pairs"] == 2
    assert out["components_with_random_ties"] == {"draws": 20, "mean": 2.0, "min": 2, "max": 2}


def test_international_share_counts_works_after_the_doctorate_only(synthetic):
    data = dataset.load(*synthetic)
    oa = data.oa_works()
    abroad, home = [{"institutions": [{"country_code": "US"}]}], [{"institutions": [{"country_code": "TR"}]}]
    oa.setdefault("W1", {"id": "W1"})["authorships"] = abroad
    oa["W2"]["authorships"] = home
    member = next(r for r in data.catalogue if r["yok_id"] == "1")       # doctorate until 2010; works of 2005 and 2012
    assert checks.international_share(data, member, None) == 0.5
    assert checks.international_share(data, member, 0) == 0.0
    assert checks.international_share(data, member, 2) is None           # 2012 is not later than 2010 + 2


def test_run_writes_aggregates_only(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    summary = checks.run(data, tmp_path / "checks")
    text = (tmp_path / "checks" / "checks.json").read_text(encoding="utf-8")
    assert json.loads(text) == json.loads(json.dumps(summary)) and summary["members"] == 3
    assert "PERSON" not in text and not any(f'"{r["yok_id"]}"' in text for r in data.records)
    assert set(summary["outside_layers"]) == set(checks.OUTSIDE)


def test_missing_openalex_works_stop_the_run(synthetic, tmp_path):
    snap, derived, _ = synthetic
    with pytest.raises(SystemExit):
        checks.run(dataset.load(snap, derived, None), tmp_path / "checks")
    assert not (tmp_path / "checks" / "checks.json").exists()


def test_the_committed_checks_reproduce_the_published_layers():
    from pathlib import Path
    results = Path(__file__).resolve().parents[1] / "results" / "2026-12-03"
    if not (results / "checks" / "checks.json").exists():
        pytest.skip("no committed checks")
    got = json.loads((results / "checks" / "checks.json").read_text(encoding="utf-8"))
    published = pd.read_csv(results / "network" / "layers.csv").set_index("layer")["core_members_in_largest"]
    assert all(got["outside_layers"][k]["members_in_largest"] == published[k] for k in ("core", "core+tr", "core+all"))
    areas = json.loads((results / "oa_areas" / "summary.json").read_text(encoding="utf-8"))
    for name in ("native", "mapped"):
        again = got["label_overlap"]["all_works"][name]
        assert {k: again[k] for k in ("mean_jaccard", "null_mean")} == {k: areas[name]["coauthor_overlap"][k] for k in ("mean_jaccard", "null_mean")}
