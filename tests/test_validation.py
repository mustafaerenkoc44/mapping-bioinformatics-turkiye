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
    sk = [{"sample_id": "S1", "portal_labels": ["A", "B"]}]
    sl = {"x": {"S1": ["A"]}, "y": {"S1": ["A", "C"]}, "z": {"S1": ["C"]}}
    assert validation.score_subfields(sk, sl) == {"samples": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
