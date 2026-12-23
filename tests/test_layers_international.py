import numpy as np

from mbt import dataset, international, layers


def test_funder_groups():
    assert layers.funder_group("-Tübitak 1001") == "TUBITAK"
    assert layers.funder_group("BAP") == "University (BAP)"
    assert layers.funder_group("Yükseköğretim Kurumları tarafından destekli bilimsel araştırma projesi") == "University (BAP)"
    assert layers.funder_group("H2020") == "International / EU"
    assert layers.funder_group("TÜSEB") == "TUSEB"
    assert layers.funder_group("Tüseb A GRUBU ACİL AR-GE PROJELERİ") == "TUSEB"
    # "Other public bodies (excluding higher education)" is not a university (BAP) fund.
    assert layers.funder_group("Diğer kamu kuruluşları (Yükseköğretim Kurumları hariç)") == "Other public"
    assert layers.funder_group("Kalkınma Bakanlığı") == "Other public"


def test_funder_members_counts_each_member_once(synthetic):
    data = dataset.load(*synthetic)
    data.records[0]["yok_profile"]["projects"] = [{"project_type": "TÜSEB"}, {"project_type": "Tüseb B GRUBU"},
                                                  {"project_type": "BAP"}]
    counts = layers.funder_members(data)
    assert counts["TUSEB"] == 1 and counts["University (BAP)"] == 1


def test_auc():
    assert layers.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert layers.auc(np.array([0.5]), np.array([0.5])) == 0.5


def test_project_graph(synthetic):
    data = dataset.load(*synthetic)
    data.records[0]["yok_profile"]["projects"] = [{"project_type": "-Tübitak 1001",
                                                   "authors": ["PERSON 1", "PERSON 3", "Somebody Else"]}]
    g, types = layers.project_graph(data)
    assert list(g.edges()) == [("1", "3")] and types["Tübitak 1001"] == 1


def test_runs_on_synthetic(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    assert layers.run(data, tmp_path / "layers")["coauthor_ties"] == 2
    summary = international.run(data, tmp_path / "international")
    assert summary["works"] >= 1 and (tmp_path / "international" / "partner_countries.csv").exists()


def test_all_modules_are_registered():
    from mbt import run
    assert list(run.MODULES) == ["census", "network", "universities", "training", "topics", "layers",
                                 "international", "temporal", "impact", "linkpred", "sensitivity", "robustness", "multiplex", "oa_areas", "gender", "tools",
                                 "identity"]


def test_outside_coauthor_balance(synthetic, tmp_path):
    summary = international.run(dataset.load(*synthetic), tmp_path / "international")
    # Member 1: one Turkish outside co-author (A900 on W2) and one foreign (A901 on W4).
    assert summary["members_foreign_share_of_outside_coauthors_median"] is not None


def test_topic_vectors_skip_shared_works(synthetic):
    data = dataset.load(*synthetic)
    oa = data.oa_works()
    for key in ("W1", "W2", "W3"):
        oa.setdefault(key, {"id": key})["primary_topic"] = {"id": f"T{key}"}
    ids, vec = layers.topic_vectors(data)
    ids_skip, vec_skip = layers.topic_vectors(data, {"W2"})
    assert ids == ids_skip == ["1", "2"]
    # With W2 (shared by members 1 and 2) the two vectors overlap; without it they do not.
    assert float(vec[0] @ vec[1]) > 0 and float(vec_skip[0] @ vec_skip[1]) == 0


def test_international_share_excludes_works_without_countries(synthetic, tmp_path):
    summary = international.run(dataset.load(*synthetic), tmp_path / "international")
    # Synthetic OpenAlex works: W2 (TR only), W3 (TR + an author without affiliation); W1 has
    # no OpenAlex record. Both have countries and neither is international.
    assert summary["works_with_countries"] == 2 and summary["international_pct"] == 0.0
