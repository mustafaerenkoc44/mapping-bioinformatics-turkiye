import pandas as pd

from mbt import dataset, training


def rec(yok_id, name, phd_title="", phd_uni="EGE ÜNİVERSİTESİ", phd_years="2010-2015", theses=()):
    return {"yok_id": yok_id, "personal": {"full_name": name},
            "yok_profile": {"education_history": [{"degree": "Doktora", "university": phd_uni,
                                                   "year_range": phd_years, "thesis_title": phd_title}]},
            "supervised_theses": list(theses)}


def test_foreign_country_variants():
    assert training.foreign_country("Texas A & M University {Texas}") == "US"
    assert training.foreign_country("The Georgia Institute of Technology") == "US"
    assert training.foreign_country("King's College London {England}") == "GB"
    assert training.foreign_country("Georg-August Universitat Göttingen") == "DE"
    assert training.foreign_country(
        "University of London-Imperial College of Science, Technology and Medicine") == "GB"
    assert training.foreign_country("Unknown Institute") == ""


def test_advisor_links_need_confirmation():
    adv = rec("1", "AYŞE TESTOĞLU", theses=[
        {"level": "Doktora", "student_name": "Mehmet Örnekoğlu", "title": "Protein structure prediction with deep learning",
         "year": 2015, "university": "EGE ÜNİVERSİTESİ"},
        {"level": "Doktora", "student_name": "ALİ DENEMEOĞLU", "title": "Something unrelated", "year": 2001,
         "university": "HACETTEPE ÜNİVERSİTESİ"},
        {"level": "Yüksek Lisans", "student_name": "ZEYNEP AK", "title": "Genome", "year": 2012,
         "university": "EGE ÜNİVERSİTESİ"},
    ])
    s1 = rec("2", "MEHMET ÖRNEKOĞLU", phd_title="Protein Structure Prediction With Deep Learning Methods")
    s2 = rec("3", "ALİ DENEMEOĞLU", phd_title="Another title", phd_uni="EGE ÜNİVERSİTESİ")      # name only: rejected
    s3 = rec("4", "ZEYNEP AK", phd_title="Genome")                                          # master's: ignored
    links = training.advisor_links([adv, s1, s2, s3])
    assert [(l["advisor"], l["student"], l["evidence"]) for l in links] == [("1", "2", "title")]


def test_university_and_year_evidence():
    adv = rec("1", "A B", theses=[{"level": "Doktora", "student_name": "C D", "title": "x", "year": 2016,
                                   "university": "EGE ÜNİVERSİTESİ"}])
    stu = rec("2", "C D", phd_title="completely different words", phd_years="2011-2015")
    assert training.advisor_links([adv, stu])[0]["evidence"] == "university+year"


def test_genealogy_depth_and_roots():
    links = [{"advisor": "1", "student": "2", "evidence": "title"}, {"advisor": "2", "student": "3", "evidence": "title"},
             {"advisor": "1", "student": "4", "evidence": "title"}, {"advisor": "8", "student": "9", "evidence": "title"}]
    people = pd.DataFrame({"yok_id": list("123489"), "university": list("aabbcc"),
                           "dept_category": ["X"] * 6}).set_index("yok_id")
    fams, summary = training.genealogy(links, people, {"1", "2", "3"})
    assert summary["families"] == 2 and summary["largest_family"] == 4 and summary["max_generations"] == 3
    assert summary["links_within_catalogue"] == 2


def test_run_on_synthetic(synthetic, tmp_path):
    summary = training.run(dataset.load(*synthetic), tmp_path / "training")
    assert summary["phd_abroad"] == 1 and summary["phd_abroad_countries"] == {"US": 1}
