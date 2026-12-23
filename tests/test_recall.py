"""Recall against core venues and the RSG guide (editor's comment 1), on invented data only."""
import gzip
import json

from mbt import recall

A, B, C, D = "a" * 16, "b" * 16, "c" * 16, "d" * 16


def _oa_work(wid, authors):
    return {"id": f"https://openalex.org/{wid}", "publication_year": 2020,
            "authorships": [{"author": {"id": f"https://openalex.org/{a}", "display_name": "SECRET NAME"},
                             "institutions": [{"country_code": cc}] if cc else []} for a, cc in authors]}


def test_minimal_work_keeps_ids_and_turkish_affiliation_only():
    w = recall.minimal_work(_oa_work("W1", [("A1001", "TR"), ("A1002", "US"), ("A1003", None), ("bad", "TR")]), "S1")
    assert w == {"id": "W1", "year": 2020, "venue": "S1",
                 "authors": [{"a": "A1001", "tr": True}, {"a": "A1002", "tr": False}, {"a": "A1003", "tr": False}]}
    assert "SECRET" not in json.dumps(w)
    assert recall.minimal_work({"id": "x"}, "S1") is None


class _Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_fetch_venues_pages_by_number_resumes_and_stops_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    monkeypatch.setattr(recall, "PER_PAGE", 1)
    calls = []

    def get(url, params, timeout):
        calls.append(params)
        assert "cursor" not in params                                # cursor paging needs an API key
        if params["filter"].startswith("primary_location.source.id:S2"):
            return _Resp(403)
        work = _oa_work("W1", [("A1001", "TR")]) if params["page"] == 1 else _oa_work("W2", [("A1002", "TR")])
        return _Resp(200, {"results": [work], "meta": {"count": 2}})

    out = recall.fetch_venues(tmp_path, get, sources=["S1", "S2"], years=(2020, 2021), log=lambda m: None)
    assert out == {"chunks_fetched_now": 2, "chunks_remaining": 2, "stopped_by": "openalex_http_403"}
    works, missing = recall.load_venue_works(tmp_path, sources=["S1", "S2"], years=(2020, 2021))
    assert [w["id"] for w in works] == ["W1", "W2"]                 # the same works in 2020 and 2021 count once
    assert missing == ["S2_2020.json.gz", "S2_2021.json.gz"]
    calls.clear()
    recall.fetch_venues(tmp_path, get, sources=["S1"], years=(2020, 2021), log=lambda m: None)
    assert calls == []                                              # cached chunks are not fetched again


def test_resolve_person_rules():
    links = {"A1": [A], "A2": [A, B]}
    by_name = {"ADA EXAMPLE": [C], "CEM EXAMPLE": [C, D], "DUP": [A, B]}
    info = {C: {"university": "UNI X"}, D: {"university": "UNI Y"}, A: {"university": "UNI Z"}, B: {"university": "UNI Z"}}
    r = lambda **k: recall.resolve_person(dict({"status": "none", "openalex": "", "names": [], "university": ""}, **k),
                                         links, by_name, info)
    assert r(openalex="A1")["academic"] == A and r(openalex="A1")["method"] == "openalex_link"
    assert r(openalex="A2", names=["Ada Example"])["method"] == "unique_name"          # a shared link is not used
    assert r(names=["Cem Example"], university="Uni Y")["academic"] == D
    assert r(names=["Dup"], university="Uni Z") == {"status": "none", "academic": None, "method": "ambiguous_name"}
    assert r(names=["Nobody"])["academic"] is None


def test_analyse_counts_recall_strict_and_rsg():
    works = [
        {"id": "W1", "venue": "S52395412", "authors": [{"a": "A1", "tr": True}, {"a": "A2", "tr": False}]},
        {"id": "W2", "venue": "S52395412", "authors": [{"a": "A1", "tr": True}, {"a": "A2", "tr": False},
                                                       {"a": "A9", "tr": True}]},
        {"id": "W3", "venue": "S19032547", "authors": [{"a": "A3", "tr": True}, {"a": "A4", "tr": True},
                                                       {"a": "A9", "tr": True}, {"a": "A5", "tr": True}]},
        {"id": "W4", "venue": "S19032547", "authors": [{"a": "A3b", "tr": False}, {"a": "A4", "tr": True},
                                                       {"a": "A5", "tr": True}]},
    ]
    links = {"A1": [A], "A2": [B], "A3": [C], "A3b": [C], "A4": [D], "A5": [A, B]}
    info = {A: {"field": "F1", "main_field": "M1", "title": "PROFESOR"}, B: {"field": "F2", "main_field": "M1", "title": "DOCENT"},
            C: {"field": "F3", "main_field": "M2", "title": "DOCENT"}, D: {"field": "F3", "main_field": "M2", "title": "PROFESOR"}}
    status = {A: "catalogue", C: "recorded_not_catalogue"}
    hp = {"links": links, "academics": info,
          "rsg": [{"status": "none", "academic": D, "method": "unique_name"},
                  {"status": "catalogue", "academic": None, "method": "none"},
                  {"status": "none", "academic": None, "method": "none"},
                  {"status": "none", "academic": A, "method": "openalex_link"}]}
    summary, by_venue = recall.analyse(works, [], hp, status, snap_authors={"A9": "catalogue", "A1": "catalogue"})
    v = summary["core_venues"]
    # A (2 works, TR), B (2 works, never TR), C (2 works through two OpenAlex ids, one TR), D (2 works, TR)
    assert v["all"] == {"academics": 4, "catalogue": 1, "recorded_not_catalogue": 1, "not_recorded": 2,
                        "recall_catalogue_pct": 25.0, "recall_recorded_pct": 50.0}
    assert v["strict_tr_affiliation"]["academics"] == 3 and v["strict_tr_affiliation"]["not_recorded"] == 1
    assert v["ambiguous_author_ids"] == 1 and v["unlinked_tr_authors_min_works"] == 1   # A5; A9
    assert v["unlinked_tr_authors_by_snapshot_openalex_id"] == {                       # A9 only (A1 is linked)
        "catalogue": 1, "recorded_not_catalogue": 0, "not_in_snapshot": 0}
    assert v["not_recorded_by_field"] == {"F3": 1} and v["not_recorded_by_title"] == {"PROFESOR": 1}
    rows = {r["venue"]: r for r in by_venue}
    assert rows["BMC Bioinformatics"]["works"] == 2 and rows["BMC Bioinformatics"]["strict_academics"] == 2
    rsg = summary["rsg"]
    assert rsg["people"] == 4 and rsg["resolved_to_yok_academic"] == 2
    assert (rsg["catalogue"], rsg["not_recorded"], rsg["not_a_yok_academic_or_unresolved"]) == (2, 1, 1)
    assert rsg["recall_catalogue_pct"] == round(100 * 2 / 3, 1)


def test_snapshot_status_uses_the_lower_case_yok_author_id():
    recs = [{"ids": {"yok_profile_id": "AAAAAAAAAAAAAAAA"}, "in_catalog": True},
            {"ids": {"yok_profile_id": "BBBBBBBBBBBBBBBB"}, "in_catalog": False},
            {"ids": {"yok_profile_id": "00000"}, "in_catalog": True}]
    assert recall.snapshot_status(recs) == {A: "catalogue", B: "recorded_not_catalogue"}


def test_snapshot_authors_maps_the_snapshots_own_openalex_ids():
    recs = [{"ids": {"openalex_author_key": "A5001"}, "in_catalog": True},
            {"ids": {"openalex_id": "https://openalex.org/A5002"}, "in_catalog": False},
            {"ids": {"openalex_author_key": "not-an-id"}, "in_catalog": True}, {"ids": {}}]
    assert recall.snapshot_authors(recs) == {"A5001": "catalogue", "A5002": "recorded_not_catalogue"}


class _Coll:
    def __init__(self, docs):
        self.docs = docs

    def find(self, query=None, projection=None):
        query = query or {}
        return [d for d in self.docs if all(d.get(k) == v for k, v in query.items())]

    def estimated_document_count(self):
        return len(self.docs)


class _DB:
    def __init__(self, **colls):
        for k, v in colls.items():
            setattr(self, k, _Coll(v))


def test_export_hocaportal_reads_links_names_and_attributes(tmp_path):
    db = _DB(
        identities=[{"entity_type": "academic", "authority": "openalex_author", "entity_id": A, "value_normalized": "A1"},
                    {"entity_type": "academic", "authority": "openalex_author", "entity_id": B, "value_normalized": "A7"},
                    {"entity_type": "academic", "authority": "orcid", "entity_id": C, "value_normalized": "A1"}],
        institutions=[{"_id": "i1", "name": "Örnek Üniversitesi"}],  # noqa
        affiliations=[{"_id": 1, "institution_id": "i1"}],
        field_scores=[{"_id": "f1", "name": "Biyoloji", "main": "Fen"}],  # noqa
        academics=[{"_id": A, "full_name": "Ada Example", "primary_affiliation_id": 1, "primary_field_id": "f1",
                    "title_raw": "PROFESÖR", "record_status": "published"},  # noqa
                   {"_id": C, "full_name": "Cem Example", "primary_affiliation_id": None, "primary_field_id": None,
                    "title_raw": "DOÇENT", "record_status": "published"}],  # noqa
    )
    out = recall.export_hocaportal(db, {"A1"}, [{"status": "none", "openalex": "", "names": ["Cem Example"],
                                                 "university": ""}])
    assert out["links"] == {"A1": [A]}                               # only wanted authors, only OpenAlex links
    assert out["academics"][A] == {"university": "ORNEK UNIVERSITESI", "field": "Biyoloji", "main_field": "Fen",  # noqa
                                   "title": "PROFESOR", "published": True}
    assert out["rsg"] == [{"status": "none", "academic": C, "method": "unique_name"}]
    assert set(out["academics"]) == {A, C} and out["academics_total"] == 2


def test_run_writes_aggregates_only(tmp_path):
    from mbt import snapshot
    cache = tmp_path / "cache"
    cache.mkdir()
    with gzip.open(cache / "S52395412_2020.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"works": [{"id": "W1", "venue": "S52395412", "authors": [{"a": "A1", "tr": True}]},
                             {"id": "W2", "venue": "S52395412", "authors": [{"a": "A1", "tr": True}]}]}, fh)
    links = tmp_path / "hp.json.gz"
    with gzip.open(links, "wt", encoding="utf-8") as fh:
        json.dump({"links": {"A1": [A]}, "academics": {A: {"field": "F", "main_field": "M", "title": "T"}}, "rsg": []}, fh)
    snap = tmp_path / "snap"
    snapshot.write_snapshot([{"yok_id": "1", "ids": {"yok_profile_id": "A" * 16}, "in_catalog": True,
                              "personal": {"full_name": "PERSON ONE"}}], snap, {"label": "t"})
    summary = recall.run(snap, cache, links, tmp_path / "out")
    assert summary["core_venues"]["all"]["catalogue"] == 1
    assert summary["core_venues"]["chunks_missing"] == len(recall.VENUES) * 10 - 1
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir())
    assert "PERSON" not in text and A not in text and "A1" not in text


def test_tr_scope_is_one_or_filter_and_takes_the_venue_from_the_work(tmp_path, monkeypatch):
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    seen = []

    def get(url, params, timeout):
        seen.append(params)
        works = [dict(_oa_work("W1", [("A1001", "TR")]), primary_location={"source": {"id": "https://openalex.org/S1"}}),
                 dict(_oa_work("W2", [("A1002", "TR")]), primary_location={"source": {"id": "https://openalex.org/S9"}})]
        return _Resp(200, {"results": works, "meta": {"count": 2}})

    assert recall.load_venue_works(tmp_path, scope="tr") == ([], ["tr_2016-2025.json.gz"])
    out = recall.fetch_venues(tmp_path, get, sources=["S1", "S2"], log=lambda m: None, scope="tr")
    assert out == {"chunks_fetched_now": 1, "chunks_remaining": 0, "stopped_by": None}
    assert seen[0]["filter"] == ("primary_location.source.id:S1|S2,authorships.institutions.country_code:TR,"
                                 "publication_year:2016-2025")
    assert "primary_location" in seen[0]["select"]
    works, missing = recall.load_venue_works(tmp_path, scope="tr")
    assert [(w["id"], w["venue"]) for w in works] == [("W1", "S1")] and missing == []   # S9 is not a venue
    recall.fetch_venues(tmp_path, get, sources=["S1", "S2"], log=lambda m: None, scope="tr")
    assert len(seen) == 1                                            # cached


def test_page_paging_refuses_queries_over_10000_results(monkeypatch):
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)

    def get(url, params, timeout):
        return _Resp(200, {"results": [_oa_work("W1", [("A1001", "TR")])] * 200, "meta": {"count": 10001}})

    import pytest
    with pytest.raises(RuntimeError, match="query_over_10000_results"):
        recall.fetch_chunk("S1", 2020, get)


def test_uni_key_compares_turkish_and_english_names():
    assert recall.uni_key("İstanbul Teknik Üniversitesi") == recall.uni_key("Istanbul Technical University")  # noqa
    assert recall.uni_key("ORTA DOĞU TEKNİK ÜNİVERSİTESİ") == recall.uni_key("Middle East Technical University")  # noqa
    assert recall.uni_key("İstanbul Üniversitesi") != recall.uni_key("Istanbul Technical University")  # noqa


def test_resolve_by_name_needs_the_university_too():
    by_name = {"ADA EXAMPLE": [A], "CEM EXAMPLE": [C], "DUP NAME": [B, D]}
    info = {A: {"university": "HACETTEPE UNIVERSITESI"}, C: {"university": "EGE UNIVERSITESI"},
            B: {"university": "HACETTEPE UNIVERSITESI"}, D: {"university": "EGE UNIVERSITESI"}}
    r = lambda names, unis=(): recall.resolve_by_name({"names": list(names), "universities": list(unis)}, by_name, info)
    assert r(["Ada Example", "A. Example"], ["Hacettepe University"]) == (A, "name_and_university")
    assert r(["Ada Example"], ["Ankara University"]) == (None, "name_other_university")   # a unique name is not enough
    assert r(["Ada Example"]) == (None, "name_other_university")
    assert r(["Dup Name"], ["Ege University"]) == (D, "name_and_university")
    assert r(["Ada Example", "Dup Name"], ["Hacettepe University"]) == (None, "ambiguous_name")
    assert r(["Nobody"], ["Hacettepe University"]) == (None, "none")


def test_fetch_author_names_keeps_turkish_affiliations_and_skips_merged_ids(monkeypatch):
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    seen = []

    def get(url, params, timeout):
        seen.append((url, params))
        return _Resp(200, {"results": [
            {"id": "https://openalex.org/A1001", "display_name": "Ada Example", "display_name_alternatives": ["A. Example"],
             "affiliations": [{"institution": {"display_name": "Hacettepe University", "country_code": "TR"}},
                              {"institution": {"display_name": "MIT", "country_code": "US"}}]},
            {"id": "https://openalex.org/A9999", "display_name": "Merged Elsewhere"}]})

    out = recall.fetch_author_names({"A1001", "A1002"}, get)
    assert out == {"A1001": {"names": ["Ada Example", "A. Example"], "universities": ["Hacettepe University"]}}
    assert seen[0][0] == recall.AUTHORS_API and seen[0][1]["filter"] == "ids.openalex:A1001|A1002"


def test_export_and_analyse_count_name_links_separately():
    db = _DB(
        identities=[{"entity_type": "academic", "authority": "openalex_author", "entity_id": A, "value_normalized": "A1001"}],
        institutions=[{"_id": "i2", "name": "Ege Üniversitesi"}], affiliations=[{"_id": 2, "institution_id": "i2"}],  # noqa
        field_scores=[],
        academics=[{"_id": A, "full_name": "Ada Example"},
                   {"_id": C, "full_name": "Cem Example", "primary_affiliation_id": 2}],
    )
    works = [{"id": f"W{i}", "venue": "S52395412", "authors": [{"a": "A1001", "tr": True}, {"a": "A1003", "tr": True},
                                                            {"a": "A1004", "tr": True}]} for i in (1, 2)]
    asked = []

    def names(ids):
        asked.append(set(ids))
        return {"A1003": {"names": ["Cem Example"], "universities": ["Ege University"]}}

    hp = recall.export_hocaportal(db, recall.venue_authors(works), [], works, names)
    assert asked == [{"A1003", "A1004"}]
    assert hp["name_links"] == {"A1003": C}
    assert hp["name_lookup"] == {"authors": 2, "methods": {"name_and_university": 1, "not_fetched": 1}}
    assert "Cem" not in json.dumps(hp["name_lookup"])
    summary, _ = recall.analyse(works, [], hp, {A: "catalogue"})
    v = summary["core_venues"]
    assert v["all"]["academics"] == 1 and v["unlinked_tr_authors_min_works"] == 2
    w = v["with_name_links"]
    assert w["name_links"] == 1 and w["unlinked_tr_authors_min_works"] == 1
    assert w["all"] == {"academics": 2, "catalogue": 1, "recorded_not_catalogue": 0, "not_recorded": 1,
                        "recall_catalogue_pct": 50.0, "recall_recorded_pct": 50.0}


def test_export_keeps_the_identity_count_when_the_name_lookup_is_refused():
    db = _DB(identities=[], institutions=[], affiliations=[], field_scores=[],
             academics=[{"_id": C, "full_name": "Cem Example"}])
    works = [{"id": f"W{i}", "venue": "S52395412", "authors": [{"a": "A1003", "tr": True}]} for i in (1, 2)]

    def refused(ids):
        raise RuntimeError("openalex_retries_exhausted")

    hp = recall.export_hocaportal(db, recall.venue_authors(works), [], works, refused)
    assert hp["name_lookup"] == {} and hp["name_links"] == {}
    assert hp["name_lookup_error"] == "openalex_retries_exhausted"
    summary, _ = recall.analyse(works, [], hp, {})
    assert "with_name_links" not in summary["core_venues"]


def test_session_sends_the_key_only_in_the_header_when_set(monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert "Authorization" not in recall._session().headers
    monkeypatch.setenv("OPENALEX_API_KEY", "invented-test-value")
    assert recall._session().headers["Authorization"] == "Bearer invented-test-value"


def test_link_check_compares_hocaportal_links_with_the_snapshots_own_ids():
    recs = [{"ids": {"yok_profile_id": A.upper(), "openalex_author_key": "A1001"}},
            {"ids": {"yok_profile_id": B.upper(), "openalex_id": "https://openalex.org/A2002"}},
            {"ids": {"yok_profile_id": C.upper()}}]
    own = recall.snapshot_ids(recs)
    assert own == {A: "A1001", B: "A2002"}
    works = [{"id": "W1", "venue": "S1", "authors": [{"a": "A1001", "tr": True}, {"a": "A1002", "tr": True},
                                                    {"a": "A3003", "tr": True}, {"a": "A4004", "tr": True}]}]
    links = {"A1001": [A], "A1002": [B], "A3003": [C], "A4004": [D]}
    status = {A: "catalogue", B: "recorded_not_catalogue", C: "catalogue"}             # D is not recorded
    assert recall.link_check(works, links, {A, B, C, D}, own, status) == {
        "same_openalex_id": 1, "other_openalex_id": 1, "snapshot_without_openalex_id": 1}
