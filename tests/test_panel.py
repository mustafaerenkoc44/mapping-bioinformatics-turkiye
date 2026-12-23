"""Human panel results (mbt.panel), on invented labels only."""
import json

import pytest

from mbt import panel


def _export():
    tasks = [
        {"key": "bio", "items": [{"id": str(i), "yok_id": str(100 + i)} for i in range(1, 5)]},
        {"key": "areas", "items": [{"id": "a1", "yok_id": "201"}, {"id": "a2", "yok_id": "202"}]},
        {"key": "identity", "items": [{"id": f"i{i}", "yok_id": str(300 + i)} for i in range(1, 4)]},
        {"key": "nonmatch", "items": [{"id": "n1", "yok_id": "401", "works": [{"wid": "w1"}, {"wid": "w2"}]},
                                      {"id": "n2", "yok_id": "402", "works": [{"wid": "w1"}]}]},
    ]
    L = lambda task, item, who, value: {"task": task, "item": item, "annotator": who, "value": value}  # noqa: E731
    labels = [
        L("bio", "1", "e1", "yes"), L("bio", "2", "e1", "yes"), L("bio", "3", "e1", "no"), L("bio", "4", "e1", "yes"),
        L("bio", "1", "e2", "yes"), L("bio", "2", "e2", "no"), L("bio", "3", "e2", "no"), L("bio", "4", "e2", "yes"),
        L("bio", "1", "trial", "yes"),                               # one trial label: below MIN_SHARE, left out
        L("areas", "a1", "e1", ["A", "B"]), L("areas", "a2", "e1", ["C"]),
        L("areas", "a1", "e2", ["A"]), L("areas", "a2", "e2", ["C"]),
        L("identity", "i1", "e1", "correct"), L("identity", "i2", "e1", "wrong"), L("identity", "i3", "e1", "correct"),
        L("identity", "i1", "e2", "correct"), L("identity", "i2", "e2", "wrong"), L("identity", "i3", "e2", "mixed"),
        L("nonmatch", "n1", "e1", {"w1": "national_not_in_oa", "w2": "oa_other_author"}),
        L("nonmatch", "n2", "e1", {"w1": "other"}),
        L("nonmatch", "n1", "e2", {"w1": "national_not_in_oa", "w2": "type_not_covered"}),
        L("nonmatch", "n2", "e2", {"w1": "other"}),
    ]
    return {"schema": panel.SCHEMA, "tasks": tasks, "labels": labels}


def test_fleiss_kappa_matches_a_hand_computed_case():
    rows = [["yes", "yes", "no"], ["no", "no", "no"], ["yes", "yes", "yes"], ["no", "yes", "no"]]
    assert panel.fleiss_kappa(rows, panel.BIO) == round(1 / 3, 3)
    assert panel.fleiss_kappa([["yes"] * 3, ["no"] * 3], panel.BIO) == 1.0
    assert panel.fleiss_kappa([], panel.BIO) is None


def test_gwet_ac1_stays_high_where_kappa_collapses():
    # The shape of the catalogue task: 256 items, both raters say yes for nearly all of them.
    a = ["yes"] * 241 + ["yes"] * 5 + ["no"] * 8 + ["no"] * 2
    b = ["yes"] * 241 + ["no"] * 5 + ["yes"] * 8 + ["no"] * 2
    po, pi = 243 / 256, (246 + 249) / 512
    assert panel.cohen_kappa(a, b) == 0.21
    assert panel.gwet_ac1(a, b, panel.BIO) == round((po - 2 * pi * (1 - pi)) / (1 - 2 * pi * (1 - pi)), 3) == 0.946
    # Balanced labels: the two coefficients are close (kappa 0.5; AC1 chance 2 * 0.375 * 0.625).
    c, d = ["yes", "yes", "no", "no"], ["yes", "no", "no", "no"]
    assert (panel.cohen_kappa(c, d), panel.gwet_ac1(c, d, panel.BIO)) == (0.5, 0.529)
    # Three categories: pi = (0.625, 0.25, 0.125) for correct, wrong, mixed; chance 0.53125 / 2.
    x, y = ["correct", "correct", "correct", "wrong"], ["correct", "correct", "mixed", "wrong"]
    assert panel.gwet_ac1(x, y, panel.IDENTITY) == round((0.75 - 0.265625) / (1 - 0.265625), 3)
    assert panel.gwet_ac1(["yes", None], ["yes", "no"], panel.BIO) == 1.0           # unlabelled pairs are left out
    assert panel.gwet_ac1([], [], panel.BIO) is None and panel.gwet_ac1(["a"], ["a"], ("a",)) is None


def test_majority_label():
    assert panel.majority_label(["yes", "yes", "no"]) == "yes"
    assert panel.majority_label(["yes", "no"]) is None
    assert panel.majority_label([None, "no"]) == "no"


def test_bio_kappa_precision_trial_labels_and_llm():
    out = panel.bio(_export(), llm_majority={"101": "yes", "102": "no", "103": "no", "104": None})
    assert out["finished_by_annotator"] == {"e1": 4, "e2": 4, "trial": 1}
    assert out["annotators"] == 2 and out["items_all_labelled"] == 4 and out["fleiss_kappa"] is None
    pair = out["pairwise"]["e1~e2"]
    assert pair["items"] == 4 and pair["agreement_pct"] == 75.0
    assert pair["kappa"] == 0.5                              # po 0.75, pe 0.5
    assert pair["ac1"] == round((0.75 - 0.46875) / (1 - 0.46875), 3)   # pi_yes 0.625: chance 2 * 0.625 * 0.375
    assert out["consensus"] == {"yes": 2, "no": 1, "no_majority": 1}
    assert out["catalogue_precision_pct"] == round(100 * 2 / 3, 1)
    assert out["undecided"] == 1                             # item 2: one yes, one no
    assert out["catalogue_precision_bounds_pct"] == {"split_as_no": 50.0, "split_as_yes": 75.0}   # 2/4, 3/4
    assert out["vs_llm_majority"] == {"items": 2, "agreement_pct": 100.0, "kappa": 1.0, "ac1": 1.0}   # 101, 103


def test_yes_share_bounds_keep_the_split_items_in():
    # 241 agreed yes, 2 agreed no, 13 split: 241/256 when the 13 count as no, 254/256 when they count as yes.
    cons = {**{f"y{i}": "yes" for i in range(241)}, **{f"n{i}": "no" for i in range(2)},
            **{f"s{i}": None for i in range(13)}}
    assert panel.yes_share_bounds(cons) == {"split_as_no": 94.1, "split_as_yes": 99.2}
    assert panel.yes_share_bounds({"a": "yes", "b": "no"}) == {"split_as_no": 50.0, "split_as_yes": 50.0}
    assert panel.yes_share_bounds({}) is None
    assert panel.bio({"schema": panel.SCHEMA, "tasks": [{"key": "bio", "items": []}], "labels": []})[
        "catalogue_precision_bounds_pct"] is None


def test_pair_means_and_decided_items():
    out = panel.bio(_export())
    assert (out["mean_pairwise_agreement_pct"], out["mean_pairwise_kappa"], out["decided"]) == (75.0, 0.5, 3)
    assert out["mean_pairwise_ac1"] == out["pairwise"]["e1~e2"]["ac1"] == 0.529
    three = panel.nominal({"a": {"1": "yes", "2": "no"}, "b": {"1": "yes", "2": "yes"},
                           "c": {"1": "yes", "2": "no"}}, panel.BIO)
    assert three["mean_pairwise_agreement_pct"] == round((50 + 100 + 50) / 3, 1)
    assert panel.nominal({}, panel.BIO)["mean_pairwise_kappa"] is None
    assert panel.nominal({}, panel.BIO)["mean_pairwise_ac1"] is None


def test_pseudonymise_keeps_labels_and_hides_accounts():
    ex = _export()
    ps = panel.pseudonymise(ex)
    assert {r["annotator"] for r in ps["labels"]} == {"A1", "A2", "A3"}
    assert [r["value"] for r in ps["labels"]] == [r["value"] for r in ex["labels"]]
    assert {r["annotator"] for r in ex["labels"]} == {"e1", "e2", "trial"}     # the input is not changed


def test_areas_jaccard_and_model_against_consensus():
    out = panel.areas(_export(), model={"201": ["A", "B"], "202": ["D"]})
    assert out["pairwise"]["e1~e2"]["mean_jaccard"] == 0.75
    assert out["mean_pairwise_jaccard"] == 0.75
    assert out["consensus_areas_per_member"] == 1.0          # {A}, {C}
    m = out["model_vs_consensus"]
    assert (m["precision"], m["recall"]) == (round(1 / 3, 3), 0.5)
    # Labels {A, B} and {D}: e1 chose {A, B} and {C}, e2 chose {A} and {C}.
    assert (out["same_areas_items"], out["common_area_items"]) == (1, 2)
    assert out["model_vs_annotator"]["e1"] == {"precision": 0.667, "recall": 0.667, "f1": 0.667}
    assert out["model_vs_annotator"]["e2"] == {"precision": 0.333, "recall": 0.5, "f1": 0.4}
    assert out["model_vs_annotator_f1"] == {"min": 0.4, "max": 0.667}
    assert out["model_labels_chosen_pct"] == {"any": 66.7, "all": 33.3}        # A by both, B by e1, D by nobody


def test_identity_consensus_and_overlap():
    out = panel.identity(_export(), overlaps={"301": 0.9, "302": 0.1, "303": float("nan")})
    assert out["consensus"] == {"correct": 1, "wrong": 1, "mixed": 0, "no_majority": 1}
    assert out["consensus_correct_pct"] == 50.0
    assert out["overlap_by_consensus"] == {"correct": {"members": 1, "median": 0.9},
                                           "wrong": {"members": 1, "median": 0.1}}


def test_nonmatch_is_counted_per_work_with_models():
    models = {"m1": {"n1:w1": "national_not_in_oa", "n1:w2": "other", "n2:w1": "other"},
              "m2": {"n1:w1": "oa_other_author", "n1:w2": "other", "n2:w1": "other"}}
    out = panel.nonmatch(_export(), models)
    assert out["works"] == 3 and out["items_all_labelled"] == 3
    assert out["pairwise"]["e1~e2"]["agreement_pct"] == round(200 / 3, 1)
    assert {k: v for k, v in out["consensus"].items() if v} == {"national_not_in_oa": 1, "no_majority": 1, "other": 1}
    assert set(out["consensus"]) == set(panel.NONMATCH) | {"no_majority"}
    assert out["models_vs_consensus"]["m1"] == {"items": 2, "agreement_pct": 100.0, "kappa": 1.0}
    assert out["models_vs_consensus"]["m2"]["agreement_pct"] == 50.0
    assert out["model_majority_vs_consensus"]["items"] == 1                    # only n2:w1 has a model majority


def test_zero_categories_even_medians_and_empty_comparisons():
    # Step 168: every consensus category is written (\PanelIdWrong must exist when no match is wrong), a median
    # of an even group is the mean of the middle two, and nothing to compare gives no score rather than zero.
    ex = _export()
    for r in ex["labels"]:
        if r["task"] == "identity":
            r["value"] = "correct"
    out = panel.identity(ex, overlaps={"301": 0.2, "302": 0.4, "303": 0.9})
    assert out["consensus"] == {"correct": 3, "wrong": 0, "mixed": 0, "no_majority": 0}
    assert out["overlap_by_consensus"]["correct"]["median"] == 0.4
    out = panel.identity(ex, overlaps={"301": 0.2, "302": 0.4})
    assert out["overlap_by_consensus"]["correct"] == {"members": 2, "median": 0.3}
    assert panel.consensus_counts({}, panel.IDENTITY) == {}
    # e1 labelled only a2 and e2 only a1: both active (half the items), no item labelled by both.
    ex["labels"] = [r for r in ex["labels"] if r["task"] != "areas" or (r["annotator"], r["item"]) in
                    {("e1", "a2"), ("e2", "a1")}]
    out = panel.areas(ex, model={"201": ["A"]})
    assert out["items_all_labelled"] == 0
    assert out["model_vs_consensus"] == {"items": 0, "precision": None, "recall": None, "f1": None,
                                         "mean_jaccard": None}


def test_partly_labelled_nonmatch_item_still_contributes_its_works():
    ex = _export()
    ex["labels"] = [r for r in ex["labels"] if not (r["task"] == "nonmatch" and r["item"] == "n2")]
    for r in ex["labels"]:
        if r["task"] == "nonmatch":
            r["value"] = {"w1": r["value"]["w1"]}                                 # w2 left open
    items, per, done = panel.task_labels(ex, "nonmatch")
    assert done == {} and per == {}                     # nobody finished half the items: no active annotator
    ex["labels"] += [{"task": "nonmatch", "item": "n2", "annotator": a, "value": {"w1": "other"}} for a in ("e1", "e2")]
    items, per, done = panel.task_labels(ex, "nonmatch")
    assert done == {"e1": 1, "e2": 1} and per["e1"]["n1"] == {"w1": "national_not_in_oa"}


def test_read_mongo_and_run_write_aggregates_only(tmp_path):
    ex = _export()

    class Coll:
        def __init__(self, docs):
            self.docs = docs

        def find(self, *a, **k):
            return self.docs

    class DB:
        annotation_tasks = Coll([dict(t, _id=t["key"]) for t in ex["tasks"]])
        annotations = Coll(ex["labels"])

    read = panel.read_mongo(DB())
    assert [t["key"] for t in read["tasks"]] == ["bio", "areas", "identity", "nonmatch"]
    assert len(read["labels"]) == len(ex["labels"])
    summary = panel.run(read, tmp_path / "out")
    assert summary["bio"]["annotators"] == 2
    assert summary["bio"]["finished_by_annotator"] == {"A1": 4, "A2": 4, "A3": 1}   # e1, e2, trial
    assert list(summary["bio"]["pairwise"]) == ["A1~A2"]
    text = (tmp_path / "out" / "panel.json").read_text(encoding="utf-8")
    assert '"101"' not in text and "n1:w1" not in text and "_consensus" not in text
    assert not any(name in text for name in ('"e1', '"e2', "trial"))


def test_load_export_checks_the_schema(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(ValueError):
        panel.load_export(p)
