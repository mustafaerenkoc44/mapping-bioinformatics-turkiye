import networkx as nx
import pytest

from mbt import dataset, universities


def test_haversine():
    assert universities.haversine_km((41.0, 29.0), (41.0, 29.0)) == 0
    assert universities.haversine_km((41.01, 28.98), (39.93, 32.86)) == pytest.approx(350, abs=10)


def test_disparity_backbone_keeps_dominant_edges():
    g = nx.Graph()
    g.add_edge("hub", "a", weight=50)
    for i in range(10):
        g.add_edge("hub", f"x{i}", weight=1)
        g.add_edge(f"x{i}", f"y{i}", weight=1)
    bb = universities.disparity_backbone(g, alpha=0.05)
    assert bb.has_edge("hub", "a")
    assert bb.has_edge("x0", "y0")            # degree-1 endpoint: always kept
    assert not bb.has_edge("hub", "x0") or bb.degree("x0") >= 1


def test_ties_and_location(synthetic):
    data = dataset.load(*synthetic)
    core = universities.network.build_graph(data, universities.network.work_members(data, data.oa_works()), "core")
    between, within, total = universities.university_ties(core)
    assert within == 0 and total == 2 and len(between) == 2
    oa_inst = {"I1": {"id": "I1", "country_code": "TR", "geo": {"city": "Ankara", "latitude": 39.9, "longitude": 32.8}},
               "I2": {"id": "I2", "country_code": "TR", "geo": {"city": "Istanbul", "latitude": 41.0, "longitude": 29.0}}}
    data.records[0]["affiliation"]["openalex"] = {"institutions": [{"id": "https://openalex.org/I1", "country_code": "TR"}]}
    unis = universities.locate_universities(data, oa_inst).set_index("university")
    assert unis.loc["ORTA DOĞU TEKNİK ÜNİVERSİTESİ", "located_by"] == "institution"
    assert unis.loc["KOÇ ÜNİVERSİTESİ", "located_by"] == "city_centroid"
    assert unis.loc["EGE ÜNİVERSİTESİ", "located_by"] == "unlocated"


def test_gravity_ppml_and_logit_converge_on_synthetic_pairs():
    import itertools
    import random

    import pandas as pd

    rnd = random.Random(1)
    rows = []
    for i in range(12):
        rows.append({"university": f"U{i}", "members": rnd.randint(1, 9), "city": f"C{i % 4}",
                     "region": f"R{i % 2}", "uni_type": "state" if i % 3 else "foundation",
                     "lat": 37 + rnd.random() * 4, "lon": 27 + rnd.random() * 15})
    unis = pd.DataFrame(rows)
    from collections import Counter
    between = Counter()
    for a, b in itertools.combinations(sorted(unis["university"]), 2):
        if rnd.random() < 0.3:
            between[(a, b)] = rnd.randint(1, 5)
    table, summary = universities.gravity(unis, between)
    assert summary["ppml_converged"] and summary["logit_converged"]
    assert set(table["model"]) == {"ppml", "logit"} and "log_distance" in set(table["term"])
