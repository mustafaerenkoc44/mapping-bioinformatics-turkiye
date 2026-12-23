import networkx as nx

from mbt import dataset, network


def test_authorship_kind():
    assert network.authorship_kind({"institutions": [{"country_code": "US"}, {"country_code": "TR"}]}) == "tr"
    assert network.authorship_kind({"institutions": [{"country_code": "DE"}]}) == "foreign"
    assert network.authorship_kind({"institutions": [], "countries": []}) == "unknown"


def test_layers_and_edges(synthetic):
    data = dataset.load(*synthetic)
    works = network.work_members(data, data.oa_works())
    assert works["W2"]["members"] == {"1", "2"}             # both list W2
    assert works["W4"]["members"] == {"1", "3"}             # 1 is an OpenAlex author of 3's work
    core = network.build_graph(data, works, "core")
    assert set(core.nodes) == {"1", "2", "3"}               # out-of-catalogue record 4 is not a node
    assert core["1"]["2"]["weight"] == 1 and core.has_edge("1", "3") and not core.has_edge("2", "3")
    tr = network.build_graph(data, works, "core+tr")
    assert "A900" in tr and "A901" not in tr and "A902" not in tr
    everyone = network.build_graph(data, works, "core+all")
    assert {"A900", "A901", "A902"} <= set(everyone)
    assert network.core_component_count(everyone) == (1, 3)
    bio = network.build_graph(data, works, "core", bio_only=True)
    assert not bio.has_edge("1", "3")                       # W4 is not a bioinformatics work


def test_bridging_and_same_attribute_share():
    g = nx.Graph()
    g.add_nodes_from(range(6))
    g.add_edges_from([(0, 1), (1, 2), (3, 4)])
    assert network.bridging(g, ks=(1, 2)) == {"lcc_share_pct": 50.0, "lcc_share_after_1_links_pct": 83.3,
                                              "lcc_share_after_2_links_pct": 100.0}
    for v in g:
        g.nodes[v]["u"] = "a" if v < 3 else "b"
    assert network.expected_same(g, "u")[0] == 1.0
    h = nx.Graph([(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 1)])        # 7 ties, one within a group
    nx.set_node_attributes(h, {1: "a", 2: "a", 3: "b", 4: "c", 5: "d", 6: "e", 7: "f"}, "u")
    obs, exp = network.expected_same(h, "u")
    assert obs == 1 / 7 and abs(exp - 9 / 49) < 1e-12                            # shares are not rounded here


def test_run_on_synthetic(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    summary = network.run(data, tmp_path / "network")
    assert summary["core"]["nodes"] == 3 and summary["core"]["edges"] == 2
    assert [l["components_with_core_members"] for l in summary["layers"]] == [1, 1, 1]
    assert (tmp_path / "network" / "layers.csv").exists()
