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
    assert summary["adjusted_models"] == {}                                # three members: no model


def test_adjusted_models_recover_a_planted_gap_and_need_enough_members():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame({"gender": ["female", "male"] * (n // 2),
                       "rank": rng.choice(["Professor", "Assistant professor"], n),
                       "culture": rng.choice(["Computational", "Hybrid"], n),
                       "career_years": rng.integers(3, 30, n).astype(float)})
    df["log_mean_fwci"] = 0.8 - 0.3 * (df["gender"] == "female") + 0.01 * df["career_years"] + rng.normal(0, 0.05, n)
    df["international_share"] = 0.4 + rng.normal(0, 0.05, n)
    models = gender.adjusted_models(df)
    fwci = models["log_mean_fwci"]
    assert fwci["n"] == n and fwci["p"] < 0.001 and fwci["ci"][0] < -0.3 < fwci["ci"][1]
    assert models["international_share"]["p"] > 0.01
    assert gender.adjusted_models(df.head(20)) == {}                       # too few members
    assert gender.adjusted_models(df[df["gender"] == "male"]) == {}         # one gender only


def test_combine_keeps_only_unanimous_female_or_male(tmp_path):
    import json

    import pytest

    labs = {"a": {"AYŞE": "F", "DENİZ": "U", "CAN": "M", "BURÇAK": "F"},
            "b": {"AYŞE": "F", "DENİZ": "U", "CAN": "M", "BURÇAK": "M"}}
    out, s = gender.combine(labs)
    assert out == {"AYŞE": "F", "BURÇAK": "U", "CAN": "M", "DENİZ": "U"}
    assert s["pairwise_agreement_pct"] == {"a~b": 75.0} and s["unanimous"] == {"F": 1, "M": 1}
    assert s["left_unknown"] == 2 and s["labels_by_labeller"]["b"] == {"F": 1, "M": 2, "U": 1}
    with pytest.raises(ValueError):
        gender.combine({"a": {"X": "F"}, "b": {"Y": "F"}})
    with pytest.raises(ValueError):
        gender.combine({"a": {"X": "female"}})
    d = tmp_path / "labels"
    d.mkdir()
    for name, lab in labs.items():
        (d / f"{name}.json").write_text(json.dumps({"labels": lab}), encoding="utf-8")
    gender.main(["--labels", str(d), "--out", str(tmp_path / "g.csv"), "--summary", str(tmp_path / "s.json")])
    assert gender.load_labels(tmp_path / "g.csv") == {"AYSE": "F", "BURCAK": "U", "CAN": "M", "DENIZ": "U"}
