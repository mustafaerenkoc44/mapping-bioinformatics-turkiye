"""Evidence and reasons for YOK works without an OpenAlex counterpart (editor's comment 2), invented data."""
import json

import pytest

from mbt import nonmatch


def test_names():
    assert nonmatch.name_parts("Yılmaz, Ayşe") == ("YILMAZ", "A")
    assert nonmatch.name_parts("A. Demir") == ("DEMIR", "A")
    assert nonmatch.same_name("AYŞE YILMAZ DEMİR", "Ayse Demir")
    assert nonmatch.same_name("AYŞE YILMAZ DEMİR", "Yilmaz, A.")
    assert not nonmatch.same_name("AYŞE YILMAZ", "Ahmet Kaya")
    assert not nonmatch.same_name("AYŞE YILMAZ", "Burak Yilmaz")
    assert nonmatch.work_doi({"doi": "https://doi.org/10.1000/ABC"}) == "10.1000/abc"
    assert nonmatch.work_doi({"doi": "10.1000/a,b"}) == ""


class R:
    def __init__(self, code, body=None):
        self.status_code, self._b = code, body

    def json(self):
        return self._b


def _oa(wid, title, authors, doi=None, year=2020, typ="article"):
    return {"id": f"https://openalex.org/{wid}", "doi": f"https://doi.org/{doi}" if doi else None, "title": title,
            "publication_year": year, "type": typ, "language": "en",
            "primary_location": {"source": {"display_name": "Journal X", "type": "journal"}},
            "authorships": [{"author": {"id": f"https://openalex.org/{a}", "display_name": n}, "raw_author_name": n}
                            for a, n in authors]}


ENTRIES = [{"yok_id": "501", "openalex": "A1", "works": [
    {"wid": "w1", "title": "Protein folding with graphs", "year": 2020, "venue": "J", "type": "article",
     "doi": "10.1000/p"},                                                              # by DOI, member on it
    {"wid": "w2", "title": "Gene networks in barley", "year": 2019, "venue": "J", "type": "article", "doi": ""},
    {"wid": "w3", "title": "Bir ulusal derleme", "year": 2018, "venue": "Dergi", "type": "article", "doi": ""},
    {"wid": "w4", "title": "Kongre bildirisi", "year": 2017, "venue": "Kongre", "type": "proceedings", "doi": ""},
    {"wid": "w5", "title": "Gene networks in barley.", "year": 2019, "venue": "J", "type": "article", "doi": ""},
]}]


def _get(calls, refuse=None):
    def get(url, params, timeout):
        calls.append(params.get("filter") or params.get("search"))
        if refuse and refuse in (params.get("search") or ""):
            return R(403)
        if "filter" in params:
            return R(200, {"results": [_oa("W10", "Protein folding with graphs", [("A1", "Ayse Yilmaz")], doi="10.1000/p")]})
        if params["search"].startswith("Gene networks"):
            return R(200, {"results": [_oa("W20", "Gene networks in barley", [("A9", "A. Yilmaz"), ("A3", "Can Kaya")],
                                           year=2019)]})
        return R(200, {"results": [_oa("W30", "Something else entirely", [("A3", "Can Kaya")])]})
    return get


def test_fetch_resumes_and_stops_on_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(nonmatch.time, "sleep", lambda s: None)
    from mbt import recall
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    calls = []
    path = tmp_path / "t.json.gz"
    out = nonmatch.fetch(ENTRIES, _get(calls, refuse="Kongre"), path, log=lambda m: None)
    assert out["dois_found"] == 1 and out["stopped_by"] == "openalex_http_403" and out["title_searches_left"] == 1
    assert calls[0] == "doi:10.1000/p"
    calls.clear()
    out = nonmatch.fetch(ENTRIES, _get(calls), path, log=lambda m: None)
    assert calls == ["Kongre bildirisi"] and out["title_searches_left"] == 0 and out["stopped_by"] is None


def test_evidence_rule_and_anonymity(tmp_path, monkeypatch):
    monkeypatch.setattr(nonmatch.time, "sleep", lambda s: None)
    path = tmp_path / "t.json.gz"
    nonmatch.fetch(ENTRIES, _get([]), path, log=lambda m: None)
    rec = {"yok_id": "501", "personal": {"full_name": "AYŞE YILMAZ"},
           "works": [{"source": "openalex", "title": "Completely different paper", "year": 2015},
                     {"source": "both", "title": "A matched paper", "year": 2016}]}
    rows, key = nonmatch.evidence(ENTRIES, {"501": rec}, nonmatch.read_cache(path))
    assert [r["id"] for r in rows] == ["n0001", "n0002", "n0003", "n0004", "n0005"]
    assert key["n0002"] == "501:w2"
    assert [r["rule"] for r in rows] == ["title_mismatch_same", "oa_other_author", "national_not_in_oa",
                                         "type_not_covered", "yok_record_error"]
    assert rows[0]["openalex"]["found_by"] == "doi" and rows[1]["openalex"]["found_by"] == "title"
    assert rows[2]["openalex"] == {"looked_up": True, "found_by": None}
    text = json.dumps(rows)
    assert "501" not in text
    assert "AYŞE" not in text and "A1" not in text and "A9" not in text
    s = nonmatch.evidence_summary(rows)
    assert s["looked_up"] == 5 and s["found_by"] == {"doi": 1, "title": 2, "not_found": 2}


def test_rule_waits_for_the_lookup():
    ev = {"closest_other_yok_record": None, "closest_openalex_only_work": None, "yok_type": "article",
          "openalex": {"looked_up": False, "found_by": None}}
    assert nonmatch.rule(ev) is None


def test_collect_checks_labels_and_writes_counts_only(tmp_path):
    rows = [{"id": "n0001", "yok_type": "article", "rule": "national_not_in_oa",
             "openalex": {"looked_up": True, "found_by": None}},
            {"id": "n0002", "yok_type": "proceedings", "rule": "type_not_covered",
             "openalex": {"looked_up": True, "found_by": "title"}},
            {"id": "n0003", "yok_type": "article", "rule": None, "openalex": {"looked_up": False, "found_by": None}}]
    key = {"n0001": "501:w1", "n0002": "501:w2", "n0003": "502:w1"}
    d = tmp_path / "labels"
    d.mkdir()
    for name, labs in {"claude": ["national_not_in_oa", "type_not_covered", "other"],
                       "grok": ["national_not_in_oa", "national_not_in_oa", "other"]}.items():
        (d / f"{name}.json").write_text(json.dumps({"labels": dict(zip(key, labs))}), encoding="utf-8")
    labels = nonmatch.read_labels(d, key)
    models, summary = nonmatch.collect(labels, key, rows)
    assert models["grok"]["501:w2"] == "national_not_in_oa"
    # Step 171: the work not looked up yet is pending, not a miss: one found of two looked up.
    assert summary["members"] == 2 and summary["found_by"] == {"not_found": 1, "title": 1, "pending": 1}
    assert summary["found_in_openalex_pct"] == 50.0
    assert summary["pairwise"]["claude~grok"]["agreement_pct"] == round(200 / 3, 1)
    assert summary["majority_reason_pct"] == {"national_not_in_oa": 50.0, "other": 50.0}
    assert summary["rule_vs_majority"] == {"works": 1, "agreement_pct": 100.0}
    assert summary["rule_vs_labeller_agreement_pct"] == {"claude": 100.0, "grok": 50.0}
    assert "501" not in json.dumps(summary) and "n0001" not in json.dumps(summary)
    (d / "bad.json").write_text(json.dumps({"labels": {"n0001": "maybe"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        nonmatch.read_labels(d, key)
