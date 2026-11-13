import csv

import pytest

from mbt import dataset, identity_check


def test_wilson_interval_matches_known_values():
    ci = identity_check.wilson(50, 50)
    assert ci["high"] == 1.0 and abs(ci["low"] - 0.9287) < 1e-3
    ci = identity_check.wilson(45, 50)
    assert abs(ci["low"] - 0.7864) < 1e-3 and abs(ci["high"] - 0.9565) < 1e-3


def test_score_excludes_unsure_and_rejects_unknown_verdicts():
    rows = [{"verdict": "correct"}] * 47 + [{"verdict": "Wrong"}, {"verdict": "unsure"}, {"verdict": " correct "}]
    r = identity_check.score(rows)
    assert (r["sampled"], r["correct"], r["wrong"], r["unsure"]) == (50, 48, 1, 1)
    assert r["precision"] == round(48 / 49, 3) and r["ci95_low"] < r["precision"] < r["ci95_high"]
    assert (r["mixed_records"], r["mixed_records_pct"]) == (0, 0.0)
    rows = [{"verdict": "correct", "mixed_record": "yes"}] * 3 + [{"verdict": "correct", "mixed_record": ""}] * 47
    r = identity_check.score(rows)
    assert (r["mixed_records"], r["mixed_records_pct"]) == (3, 6.0)
    with pytest.raises(ValueError):
        identity_check.score([{"verdict": "yes"}])
    with pytest.raises(ValueError):
        identity_check.score([{"verdict": ""}])


def test_sample_is_seeded_and_only_takes_matched_members(synthetic):
    data = dataset.load(*synthetic)
    a = identity_check.sample(data, n=2)
    b = identity_check.sample(data, n=2)
    assert [r["yok_id"] for r in a] == [r["yok_id"] for r in b]
    assert len(a) == 2 and {r["yok_id"] for r in a} <= {"1", "2", "3"}
    assert all(r["openalex_url"].startswith("https://openalex.org/A") for r in a)
    assert [r["sample_id"] for r in a] == ["I01", "I02"]
    assert len(identity_check.sample(data, n=50)) == 3


def test_cli_score_writes_counts_only(tmp_path):
    path = tmp_path / "decisions.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample_id", "name", "verdict"])
        w.writeheader()
        for i in range(50):
            w.writerow({"sample_id": f"I{i:02d}", "name": "PERSON", "verdict": "correct"})
    assert identity_check.main(["score", "--decisions", str(path), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out" / "hand_check.json").read_text(encoding="utf-8")
    assert "PERSON" not in text and '"precision": 1.0' in text
