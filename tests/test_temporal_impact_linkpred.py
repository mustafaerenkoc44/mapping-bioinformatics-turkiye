from collections import Counter

import numpy as np
import pandas as pd
import pytest

from mbt import dataset, impact, linkpred, temporal


def test_windows():
    assert temporal.windows(2026) == [(2001, 2005), (2006, 2010), (2011, 2015), (2016, 2020), (2021, 2025)]
    assert temporal.windows(2012) == [(2001, 2005), (2006, 2010)]


def test_first_year_and_active():
    works = {"W1": {"members": {"a", "b"}, "year": 2010}, "W2": {"members": {"a"}, "year": 2004},
             "W3": {"members": {"c"}, "year": None}}
    assert temporal.first_year(works) == {"a": 2004, "b": 2010}
    assert temporal.active_members(works, (2006, 2010)) == {"a", "b"}


def test_cosine_and_precision():
    assert linkpred.cosine(Counter({"t": 1}), Counter({"t": 3})) == pytest.approx(1.0)
    assert linkpred.cosine(Counter(), Counter({"t": 1})) == 0.0
    y = np.array([1, 0, 1, 0])
    assert linkpred.precision_at(y, np.array([0.9, 0.8, 0.7, 0.1]), 2) == 0.5


def test_split_has_no_leakage(synthetic):
    data = dataset.load(*synthetic)
    works = linkpred.network.work_members(data, data.oa_works())
    df = linkpred.split(data, works, 2012, 2026)
    # By 2012, members 1 and 2 are already linked (W2, 2012): never a candidate.
    assert not ((df["a"] == "1") & (df["b"] == "2")).any()
    assert set(df.columns) >= set(linkpred.FEATURES) | {"label"}


def test_evaluate_ranks_a_perfect_feature_first():
    rng = np.random.default_rng(0)
    def frame(n):
        y = (rng.random(n) < 0.2).astype(int)
        d = {f: rng.random(n) for f in linkpred.FEATURES}
        d["common_neighbours"] = y + rng.random(n) * 0.1
        d["neg_path_length"] = y + rng.random(n) * 0.1
        d["label"] = y
        return pd.DataFrame(d)
    table = linkpred.evaluate(frame(3000), frame(1000)).set_index("model")   # leaves need >= 200 rows
    assert table.loc["common_neighbours", "roc_auc"] == 1.0
    assert table.loc["gradient_boosting", "roc_auc"] > 0.9


def test_modules_run_on_synthetic(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    assert len(temporal.run(data, tmp_path / "temporal")["windows"]) == 5
    assert isinstance(impact.run(data, tmp_path / "impact"), dict)
    assert linkpred.run(data, tmp_path / "linkpred")["test_pairs"] >= 0


def test_portal_model_exports_plain_numbers():
    rng = np.random.default_rng(1)
    def frame(n):
        y = (rng.random(n) < 0.2).astype(int)
        d = {f: rng.random(n) for f in linkpred.FEATURES}
        d["subfield_jaccard"] = y * 0.5 + rng.random(n) * 0.2
        d["label"] = y
        return pd.DataFrame(d)
    m = linkpred.portal_model(frame(2000), frame(800))
    assert m["features"] == list(linkpred.PORTAL_FEATURES)
    assert len(m["coef"]) == len(m["mean"]) == len(m["scale"]) == 4
    assert m["coef"][2] > 0 and m["test_roc_auc"] > 0.9


def test_split_uses_given_subfield_labels(synthetic):
    """Database paper (advisor 2026-11-11): the sub-field feature can come from titles up to the cutoff."""
    data = dataset.load(*synthetic)
    ids = sorted(r["yok_id"] for r in data.catalogue)[:3]
    works = {"w1": {"year": 2010, "members": [ids[0], ids[1]], "external": {}, "bio": True},
             "w2": {"year": 2011, "members": [ids[1], ids[2]], "external": {}, "bio": True}}
    base = linkpred.split(data, works, 2012, 2026)
    assert len(base)            # the pair ids[0]-ids[2] is a candidate
    same = linkpred.split(data, works, 2012, 2026, labels={m: {"Proteomics"} for m in ids})
    assert set(same["subfield_jaccard"]) == {1.0}
    none = linkpred.split(data, works, 2012, 2026, labels={})
    assert set(none["subfield_jaccard"]) == {0.0}


def test_run_gives_every_split_the_labels_of_its_own_cutoff(synthetic, tmp_path, monkeypatch):
    """A {cutoff} path: the training splits (2011, 2014, 2017) and the test split (2020) each read the
    labels from titles up to their own cutoff, so no feature sees the years it predicts."""
    import json
    data = dataset.load(*synthetic)
    for cutoff in (*linkpred.TRAIN_CUTOFFS, linkpred.TEST_CUTOFF):
        (tmp_path / f"labels_{cutoff}.jsonl").write_text(
            json.dumps({"yok_id": "1", "areas": [f"Area {cutoff}"]}) + "\n", encoding="utf-8")
    seen = {}

    def fake_split(data, works, cutoff, until, labels=None):
        seen[cutoff] = labels
        raise RuntimeError("stop")
    monkeypatch.setattr(linkpred, "split", fake_split)
    try:
        linkpred.run(data, tmp_path / "out", subfield_labels=tmp_path / "labels_{cutoff}.jsonl")
    except RuntimeError:
        pass
    assert seen[linkpred.TRAIN_CUTOFFS[0]] == {"1": {f"Area {linkpred.TRAIN_CUTOFFS[0]}"}}
