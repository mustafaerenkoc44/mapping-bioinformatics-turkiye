from collections import Counter

import networkx as nx
import pytest

from mbt import dataset, topics


def test_rca_restricted_to_shared_topics():
    community = Counter({"T1": 6, "T2": 2, "T9": 2})               # T9 absent from the baseline
    baseline = {"T1": {"count": 100, "name": "a"}, "T2": {"count": 300, "name": "b"}, "T3": {"count": 10 ** 6}}
    df = topics.rca_table(community, baseline, {}, min_works=5).set_index("topic")
    assert set(df.index) == {"T1", "T2"}
    assert df.loc["T1", "rca"] == pytest.approx((6 / 8) / (100 / 400), abs=0.01)
    assert df.loc["T1", "stable"] and not df.loc["T2", "stable"]


def test_emerging_patterns():
    class D:
        ref_year = 2026
    works = {"W1": {"publication_year": 2021, "title": "Single-cell RNA atlas", "topics": []},
             "W2": {"publication_year": 2021, "title": "A transformer for proteins", "topics": []},
             "W3": {"publication_year": 2022, "title": "Plain", "topics": [{"display_name": "COVID-19 epidemiology"}]}}
    em = topics.emerging(D(), works).set_index("year")
    assert em.loc[2021, "works"] == 2 and em.loc[2021, "Single-cell"] == 1 and em.loc[2021, "Deep learning"] == 1
    assert em.loc[2022, "COVID-19"] == 1


def test_coauthor_overlap_detects_shared_areas():
    g = nx.Graph([(f"a{i}", f"b{i}") for i in range(30)])
    areas = {}
    for i in range(30):
        lab = {f"area{i % 6}"}
        areas[f"a{i}"] = lab
        areas[f"b{i}"] = set(lab)
    res = topics.coauthor_area_overlap(g, areas, n_perm=200)
    assert res["mean_jaccard"] == 1.0 and res["p_value"] < 0.05


def test_run_on_synthetic(synthetic, tmp_path):
    summary = topics.run(dataset.load(*synthetic), tmp_path / "topics")
    assert summary["labelled_members"] == 0 and (tmp_path / "topics" / "emerging.csv").exists()


def test_run_writes_core_rca_tables(synthetic, tmp_path):
    import json

    import pandas as pd
    snap, derived, oa = synthetic
    data = dataset.load(snap, derived, oa)
    base = oa.parent.parent / "baselines" / oa.name
    base.mkdir(parents=True)
    groups = {"T1": {"name": "x", "count": 5000}, "T2": {"name": "y", "count": 1000}}
    for name in ("world", "turkiye"):
        (base / f"topics_{name}.json").write_text(json.dumps({"groups": groups}))
    oa_works = data.oa_works()
    core = {"id": "https://openalex.org/T1", "display_name": "x",
            "field": {"id": "https://openalex.org/fields/13"}, "subfield": {"id": "https://openalex.org/subfields/1312"}}
    clinical = {"id": "https://openalex.org/T2", "display_name": "y",
                "subfield": {"id": "https://openalex.org/subfields/2730"}}      # field 27 (Medicine) from the subfield id
    for key, topic in (("W1", core), ("W2", core), ("W3", clinical)):
        oa_works.setdefault(key, {"id": key})["primary_topic"] = topic
    summary = topics.run(data, tmp_path / "topics")
    assert {"rca_community_vs_world", "rca_community_vs_turkiye"} <= set(summary)
    assert "rca_turkiye_vs_world" not in summary
    assert summary["core_fields"]["topics"] == 1 and summary["core_fields"]["works"] == 2
    assert summary["core_fields"]["share_pct"] == 66.7
    table = pd.read_csv(tmp_path / "topics" / "rca_community_vs_turkiye.csv")
    assert list(table["topic"]) == ["T1"]                                        # the clinical topic is left out
    assert dict(pd.read_csv(tmp_path / "topics" / "topics.csv").set_index("topic")["field"]) == {"T1": 13, "T2": 27}


def test_rca_table_without_shared_topics_is_empty():
    assert topics.rca_table(Counter({"T9": 3}), {"T1": {"count": 5}}, {}).empty


def _works(prefix, **topic_counts):
    """{work id: topic} with the given number of works per topic."""
    return {f"{prefix}{t}{i}": t for t, n in topic_counts.items() for i in range(n)}


def test_area_topic_lift_needs_the_minimum_works():
    member_works = {"1": _works("a", Genomics=6, Epigenetics=4), "2": _works("b", Genomics=2, Ecology=20)}
    labelled = {"1": {"Genomics area"}, "2": {"Other"}}
    rows = topics.area_topic_lift(member_works, labelled, ["Genomics area", "Other"])
    assert topics.LIFT_MIN_WORKS == 5
    assert [(r["area"], r["openalex_topic"], r["works"]) for r in rows] == [
        ("Genomics area", "Genomics", 6), ("Other", "Ecology", 20)]          # Epigenetics: 4 works, left out
    assert rows[0]["lift"] == round((6 / 10) / (8 / 32), 2)
    assert len(topics.area_topic_lift(member_works, labelled, ["Genomics area"], min_works=3)) == 2


def test_area_topic_lift_counts_a_shared_work_once_and_needs_a_lift_above_one():
    # Step 170: five members of one label sharing a work counted it five times, and lifts below 1 were listed.
    shared = _works("s", Genomics=5)
    member_works = {str(i): dict(shared) for i in range(1, 6)}
    member_works["6"] = _works("o", Genomics=5, Ecology=5)
    labelled = {str(i): {"Genomics area"} for i in range(1, 6)}
    labelled["6"] = {"Mixed area"}
    rows = topics.area_topic_lift(member_works, labelled, ["Genomics area", "Mixed area"])
    # All works: 10 Genomics, 5 Ecology (not 30 and 5). Genomics area: 5 of 5 Genomics.
    assert rows == [{"area": "Genomics area", "openalex_topic": "Genomics", "works": 5, "lift": 1.5},
                    {"area": "Mixed area", "openalex_topic": "Ecology", "works": 5, "lift": 1.5}]
    # Mixed area's Genomics share (5/10) is below its overall share (10/15): lift 0.75, not listed.
