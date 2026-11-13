"""mbt.relabel: sub-field labels from titles up to the cutoff (synthetic data, a fake model)."""
from __future__ import annotations

import json
import types

from mbt import relabel


def _flag(bio=True, kind="article", excluded=False):
    return {"bio": bio, "kind": kind, "excluded": excluded}


def test_titles_up_to_keeps_scored_bio_titles_until_the_cutoff():
    rec = {"yok_id": "1", "works": [
        {"title": "Early genome work", "year": "2015"},
        {"title": "Late genome work", "year": 2021},
        {"title": "Not bioinformatics", "year": 2016},
        {"title": "A thesis-like item", "year": 2017},
        {"title": "Cutoff year work", "year": 2020},
    ]}
    flags = [_flag(), _flag(), _flag(bio=False), _flag(kind="book"), _flag()]
    assert relabel.titles_up_to(rec, flags, 2020, 2026) == [("Early genome work", 2015), ("Cutoff year work", 2020)]


def _fake_aso():
    def parse(text, count):
        return json.loads(text)["labels"][:count]

    def shares(labels, total):
        out = {}
        for label in labels:
            if label:
                out[label] = out.get(label, 0) + 100.0 / total
        return out

    return types.SimpleNamespace(
        TITLE_LABEL_CHUNK=2,
        build_title_label_prompt=lambda chunk: json.dumps(chunk),
        parse_title_labels=parse,
        area_shares=shares,
        latest_years=lambda labels, years: {l: y for l, y in zip(labels, years) if l},
        top_areas=lambda s, latest=None: sorted(s, key=lambda a: -s[a])[:3],
        share_list=lambda s, latest=None: [{"area": a, "pct": round(p)} for a, p in sorted(s.items())],
    )


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)

    def generate(self, model, prompt, json_mode=False):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"labels": answer})


def test_label_member_uses_the_portal_method_and_drops_excluded_areas():
    titles = [("a", 2010), ("b", 2011), ("c", 2012)]
    client = FakeClient([["Proteomics", "Transcriptomics"], ["Proteomics"]])
    row = relabel.label_member(titles, _fake_aso(), client, "m", excluded={"Transcriptomics"})
    assert row["areas"] == ["Proteomics"]
    assert row["titles"] == 3 and row["answered"] == 3 and row["failed_chunks"] == 0


def test_a_failed_chunk_is_left_out():
    titles = [("a", 2010), ("b", 2011), ("c", 2012)]
    client = FakeClient([RuntimeError("down"), ["Metabolomics"]])
    row = relabel.label_member(titles, _fake_aso(), client, "m")
    assert row["answered"] == 1 and row["failed_chunks"] == 1 and row["areas"] == ["Metabolomics"]


def test_no_titles_gives_no_areas():
    row = relabel.label_member([], _fake_aso(), FakeClient([]), "m")
    assert row == {"areas": [], "shares": [], "titles": 0, "answered": 0, "failed_chunks": 0, "title_labels": []}


def test_per_title_labels_are_stored_and_earlier_cutoffs_derived_without_the_model():
    titles = [("a", 2009), ("b", 2012), ("c", 2015), ("d", 2019)]
    client = FakeClient([["Proteomics", "Metabolomics"], [None, "Metabolomics"]])
    row = {"yok_id": "1", "model": "m", **relabel.label_member(titles, _fake_aso(), client, "m")}
    assert row["title_labels"] == [[2009, "Proteomics"], [2012, "Metabolomics"], [2015, None], [2019, "Metabolomics"]]
    assert all(len(pair) == 2 and isinstance(pair[0], int) for pair in row["title_labels"])  # no titles stored
    early = relabel.derive(row, 2010, _fake_aso())
    assert early["areas"] == ["Proteomics"] and early["answered"] == 1
    mid = relabel.derive(row, 2015, _fake_aso())
    assert mid["answered"] == 3 and set(mid["areas"]) == {"Proteomics", "Metabolomics"}
    full = relabel.derive(row, 2020, _fake_aso())
    assert full["areas"] == row["areas"] and full["answered"] == row["answered"]
    assert relabel.derive(row, 2005, _fake_aso())["areas"] == []
    assert relabel.derive(row, 2020, _fake_aso(), excluded={"Metabolomics"})["areas"] == ["Proteomics"]


def test_load_labels_reads_the_output(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"yok_id": "7", "areas": ["Proteomics"]}) + "\n\n", encoding="utf-8")
    assert relabel.load_labels(path) == {"7": {"Proteomics"}}
