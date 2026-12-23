import json

from mbt import dataset, validation


def test_dossier_has_no_identifiers(synthetic):
    data = dataset.load(*synthetic)
    d = validation.dossier(data.records[0], 2026)
    text = json.dumps(d, ensure_ascii=False)
    assert "PERSON" not in text and "ÜNİVERSİTESİ" not in text and "0000-" not in text
    assert d["rank"] == "Professor" and d["publications"][0]["year"] == 2012


def test_samples_are_seeded_and_stratified(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    a = validation.sample_community(data, n_in=2, n_out=1)
    b = validation.sample_community(data, n_in=2, n_out=1)
    assert a == b and sum(k["in_catalog"] for k in a) == 2 and len(a) == 3
    validation.write_task(data, a, tmp_path, "community")
    assert "yok_id" not in (tmp_path / "community_dossiers.jsonl").read_text(encoding="utf-8")
    assert "yok_id" in (tmp_path / "community_key.private.jsonl").read_text(encoding="utf-8")


def test_scores():
    key = [{"sample_id": "C1", "in_catalog": True}, {"sample_id": "C2", "in_catalog": True},
           {"sample_id": "C3", "in_catalog": False}, {"sample_id": "C4", "in_catalog": False}]
    labels = {"a": {"C1": "yes", "C2": "no", "C3": "yes", "C4": "no"},
              "b": {"C1": "yes", "C2": "no", "C3": "yes", "C4": "no"},
              "c": {"C1": "yes", "C2": "yes", "C3": "unsure", "C4": "no"}}
    s = validation.score_community(key, labels)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 1) and s["precision"] == 0.5
    assert s["pairwise_kappa"]["a~b"] == 1.0
    assert validation.majority(["yes", "no", "unsure"]) is None
    assert "by_stratum" not in s
    for k, st in zip(key, ["catalogue", "catalogue", "near_miss", "random_outside"]):
        k["stratum"] = st
    by = validation.score_community(key, labels)["by_stratum"]
    assert by == {"catalogue": {"decided": 2, "yes_pct": 50.0}, "near_miss": {"decided": 1, "yes_pct": 100.0},
                  "random_outside": {"decided": 1, "yes_pct": 0.0}}
    sk = [{"sample_id": "S1", "portal_labels": ["A", "B"]}]
    sl = {"x": {"S1": ["A"]}, "y": {"S1": ["A", "C"]}, "z": {"S1": ["C"]}}
    assert validation.score_subfields(sk, sl) == {"samples": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_all_catalogue_design_with_strata(synthetic):
    data = dataset.load(*synthetic)
    key = validation.sample_community(data, n_in=None, n_out=2)
    assert sorted(k["yok_id"] for k in key if k["in_catalog"]) == ["1", "2", "3"]
    assert {k["yok_id"]: k["stratum"] for k in key}["4"] == "near_miss"
    assert {k["stratum"] for k in key if k["in_catalog"]} == {"catalogue"}
    assert validation.score_band(50) == "0-99" and validation.score_band(250) == "200-299"
    assert validation.score_band(900) == "500+"


def test_score_writes_majority_and_disagreement(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    folder = tmp_path / "v"
    key = validation.sample_community(data, n_in=None, n_out=2)
    validation.write_task(data, key, folder, "community")
    validation.write_task(data, validation.sample_subfields(data), folder, "subfields")
    sid = {k["yok_id"]: k["sample_id"] for k in key}
    labels = {"a": {"community": {sid["1"]: "yes", sid["2"]: "yes", sid["3"]: "no", sid["4"]: "no"}},
              "b": {"community": {sid["1"]: "yes", sid["2"]: "no", sid["3"]: "no", sid["4"]: "no"}},
              "c": {"community": {sid["1"]: "yes", sid["2"]: "yes", sid["3"]: "yes", sid["4"]: "no"}, "model": "M"}}
    scores, llm = validation.score(data, folder, labels)
    assert llm == {"1": "yes", "2": "yes", "3": "no", "4": "no"}
    d = scores["community"]["disagreement"]
    assert d["samples_all_labelled"] == 4 and d["split_pct"] == 50.0
    assert d["split_by"]["stratum"]["near_miss"] == {"samples": 1, "pct": 0.0}
    assert d["yes_share_by"]["c"]["stratum"]["catalogue"] == {"samples": 3, "pct": 100.0}
    assert scores["community"]["label_counts"]["b"] == {"yes": 1, "no": 3}
    assert scores["labellers"] == {"a": "a", "b": "b", "c": "M"}
    text = json.dumps(scores)
    assert '"1"' not in text and "PERSON" not in text and "C00" not in text
