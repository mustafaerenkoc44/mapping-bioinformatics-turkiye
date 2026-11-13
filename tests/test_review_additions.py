"""Core-periphery fit, rising-star detail, position groups, culture profiles, identity selection."""
import itertools

import networkx as nx
import numpy as np
import pandas as pd

from mbt import identity, impact, network, topics


def brute_rho(g, core):
    """Pearson correlation over core-core and periphery-periphery pairs, by enumeration."""
    xs, ys = [], []
    for a, b in itertools.combinations(g.nodes(), 2):
        in_a, in_b = a in core, b in core
        if in_a != in_b:
            continue
        xs.append(int(g.has_edge(a, b)))
        ys.append(int(in_a and in_b))
    return float(np.corrcoef(xs, ys)[0, 1])


def test_core_periphery_fit_matches_enumeration_and_finds_the_clique():
    g = nx.complete_graph(5)
    for i in range(5, 15):
        g.add_edge(i, i % 5)
    rho, k = network._cp_fit(g)
    assert k == 5 and rho == 1.0
    h = nx.gnm_random_graph(14, 25, seed=3)
    rho, k = network._cp_fit(h)
    core = sorted(h.nodes(), key=lambda v: (-h.degree(v), str(v)))[:k]
    assert abs(rho - brute_rho(h, set(core))) < 1e-9


def test_core_periphery_against_rewired_graphs():
    g = nx.complete_graph(6)
    for i in range(6, 30):
        g.add_edge(i, i % 6)
    out = network.core_periphery(g, n_random=5)
    # A clique core with pendant leaves keeps its pattern under degree-preserving rewiring.
    assert out["core_size"] == 6 and out["rho"] == 1.0 and out["rho_random_mean"] <= out["rho"]
    assert 0 <= out["p_random_ge"] <= 1 and out["edges_inside_core_pct"] == round(100 * 15 / 39, 1)
    lattice = network.core_periphery(nx.grid_2d_graph(6, 6), n_random=5)
    assert lattice["rho"] < 0.5   # a regular grid has no core
    assert network.core_periphery(nx.path_graph(5)) == {}


def frame(rising, in_lcc, degree):
    n = len(rising)
    return pd.DataFrame({"rising_star": rising, "in_lcc": in_lcc, "log_degree": np.log1p(degree),
                         "betweenness_z": np.linspace(-1, 1, n), "career_years": np.arange(n) % 7 + 3,
                         "mean_fwci": np.linspace(0.5, 2.0, n), "top10_share": np.linspace(0, 0.4, n)})


def test_rising_star_detail_reports_separation_by_counts():
    df = frame([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1],
               [3, 4, 2, 5, 1, 0, 0, 2, 0, 6, 0, 1])
    out = impact.rising_star_detail(df)
    assert (out["rising_stars"], out["rising_in_lcc"], out["others"], out["others_in_lcc"]) == (3, 3, 9, 5)
    assert 0 < out["fisher_p"] <= 1 and out["n"] == 12


def test_position_groups_hide_small_cells():
    df = frame([0] * 10, [0, 0, 0, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 2, 1, 4, 4, 5, 9])
    out = impact.position_groups(df)
    assert set(zip(out["degree_group"], out["in_lcc"])) == {("0", 0), ("1-2", 1), ("3-5", 1)}
    assert (out["members"] >= impact.MIN_GROUP).all()


def test_culture_area_profiles_are_shares_of_labelled_members():
    people = pd.DataFrame({"culture": ["Computational", "Computational", "Hybrid"]}, index=["a", "b", "c"])
    out = topics.culture_area_profiles(people, {"a": {"X"}, "b": {"X", "Y"}, "c": {"Y"}}, ["X", "Y"])
    assert out.loc["X", "Computational"] == 100.0 and out.loc["Y", "Computational"] == 50.0
    assert out.loc["Y", "Hybrid"] == 100.0 and out.loc["Labelled members", "Computational"] == 2


def test_matched_vs_unmatched_on_synthetic(synthetic):
    from mbt import dataset
    data = dataset.load(*synthetic)
    table, summary = identity.matched_vs_unmatched(data, [True] * (len(data.catalogue) - 1) + [False])
    assert summary["matched"] + summary["unmatched"] == len(data.catalogue) and summary["unmatched"] == 1
    assert set(table["group"]) == {"matched", "unmatched"}
