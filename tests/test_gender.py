from mbt import dataset, gender


def test_gender_of_uses_first_name_and_unknown_default():
    labels = {"AYSE": "F", "MEHMET": "M", "DENIZ": "U"}
    assert gender.gender_of("AYŞE TESTOĞLU", labels) == "female"
    assert gender.gender_of("MEHMET ALİ DEMİR", labels) == "male"
    assert gender.gender_of("DENİZ AK", labels) == "unknown"
    assert gender.gender_of("ZEYNEP AK", labels) == "unknown"
    assert gender.gender_of("", labels) == "unknown"


def test_run_skips_without_labels_and_runs_with_them(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    assert gender.run(data, tmp_path / "g", tmp_path / "missing.csv") == {"skipped": "no label file"}
    labels = tmp_path / "labels.csv"
    labels.write_text("first_name,label\nPERSON,F\n", encoding="utf-8")
    summary = gender.run(data, tmp_path / "g", labels)
    assert summary["classified_pct"] == 100.0 and summary["female_pct"] == 100.0
