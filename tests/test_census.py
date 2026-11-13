import json

import pytest

from mbt import census, classify, dataset, institutions, run, stats


def test_rank_and_department_rules():
    assert classify.rank("PROFESÖR") == "Professor"  # noqa
    assert classify.rank("DOKTOR ÖĞRETİM ÜYESİ") == "Assistant professor"
    assert classify.rank("UZMAN") == "Other"
    dc = classify.department_category
    assert dc("MÜHENDİSLİK FAKÜLTESİ", "BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ") == "Computer science & informatics"
    assert dc("ENFORMATİK ENSTİTÜSÜ", "SAĞLIK BİLİŞİMİ ANABİLİM DALI") == "Computer science & informatics"
    assert dc("TIP FAKÜLTESİ", "TEMEL TIP BİLİMLERİ BÖLÜMÜ") == "Medicine & pharmacy"
    assert dc("MÜHENDİSLİK VE DOĞA BİLİMLERİ FAKÜLTESİ",
              "MOLEKÜLER BİYOLOJİ, GENETİK VE BİYOMÜHENDİSLİK BÖLÜMÜ") == "Molecular biology, genetics & biology"
    assert dc("MÜHENDİSLİK FAKÜLTESİ", "KİMYA-BİYOLOJİ MÜHENDİSLİĞİ BÖLÜMÜ") == "Bioengineering & biotechnology"
    assert dc("MÜHENDİSLİK FAKÜLTESİ", "KİMYA MÜHENDİSLİĞİ BÖLÜMÜ") == "Other engineering"
    assert dc("TARIM BİLİMLERİ VE TEKNOLOJİLERİ FAKÜLTESİ",
              "TARIMSAL GENETİK MÜHENDİSLİĞİ BÖLÜMÜ") == "Bioengineering & biotechnology"
    assert dc("REKTÖRLÜK", "") == "Other"
    assert set(classify.CULTURE) == set(classify.DEPARTMENT_ORDER)


def test_university_lookup_aliases_and_regions():
    assert institutions.fold("İSTANBUL ÜNİVERSİTESİ-CERRAHPAŞA") == "ISTANBUL UNIVERSITESI CERRAHPASA"
    row = institutions.lookup("ULUDAĞ ÜNİVERSİTESİ")
    assert row["city"] == "Bursa" and row["region"] == "TR4 East Marmara" and row["type_en"] == "state"
    assert institutions.lookup("BEZM-İ ÂLEM VAKIF ÜNİVERSİTESİ")["type_en"] == "foundation"
    assert institutions.lookup("Stanford University") is None
    assert sum(len(v) for v in institutions.NUTS1.values()) == 81
    assert all(r["region"] for r in institutions.table().values())


def test_gini_and_lorenz():
    assert stats.gini([1, 1, 1, 1]) == 0
    assert stats.gini([0, 0, 0, 10]) == pytest.approx(0.75)
    assert stats.lorenz([1, 3])[-1] == (1.0, 1.0)
    assert stats.top_share([5, 3, 2], 1) == 0.5


def test_people_table(synthetic):
    data = dataset.load(*synthetic)
    people = data.people().set_index("yok_id")
    assert people.loc["1", "entry_year"] == 2005 and people.loc["1", "n_bio_works"] == 2
    assert people.loc["1", "phd_in_turkiye"] == False  # noqa: E712
    assert people.loc["2", "phd_in_turkiye"] == True  # noqa: E712
    assert people.loc["3", "entry_year"] is None or people["entry_year"].isna()["3"]
    assert people.loc["2", "city"] == "İstanbul" and people.loc["2", "uni_type"] == "foundation"
    assert not people.loc["4", "in_catalog"]


def test_census_counts_shared_works_once(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    summary = census.run(data, tmp_path / "census")
    assert summary["n_catalogue"] == 3 and summary["n_records"] == 4
    assert summary["unique_bio_works"] == 3          # W1, W2 (shared), W3; W9 is out of catalogue
    assert summary["phd_abroad_pct"] == pytest.approx(33.3)
    assert (tmp_path / "census" / "entry_years.csv").read_text().splitlines()[1].startswith("2005,1,1")


def test_run_writes_summary_with_provenance(synthetic, tmp_path):
    snap, derived, oa = synthetic
    assert run.main(["--snapshot", str(snap), "--derived", str(derived), "--openalex", str(oa),
                     "--out", str(tmp_path / "results"), "--only", "census"]) == 0
    summary = json.loads((tmp_path / "results" / "test" / "summary.json").read_text(encoding="utf-8"))
    assert summary["census"]["n_catalogue"] == 3
    assert summary["provenance"]["ref_year"] == 2026
    assert summary["provenance"]["scoring_config"]["min_score"] == 200
    assert "updated_by" not in json.dumps(summary)


def test_holdings_count_theses_projects_and_patents():
    from types import SimpleNamespace
    data = SimpleNamespace(catalogue=[
        {"supervised_theses": [{"level": "DOKTORA"}, {"level": "YÜKSEK LİSANS"}],  # noqa: fixture-data
         "yok_profile": {"projects": [{}, {}]}, "patents": [{}]},
        {"supervised_theses": [{"level": "BÜTÜNLEŞİK DOKTORA"}], "yok_profile": {}},  # noqa: fixture-data
        {"yok_profile": {"projects": [{}]}},
    ])
    assert census.holdings(data) == {"supervised_theses": 3, "doctoral_theses": 2, "members_with_theses": 2,
                                     "projects": 3, "members_with_projects": 2, "patents": 1,
                                     "members_with_patents": 1}
