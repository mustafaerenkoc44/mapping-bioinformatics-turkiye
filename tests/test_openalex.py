from mbt import openalex


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body or {}

    def json(self):
        return self._body


def fake_get(responses):
    calls = []

    def get(url, params=None, timeout=None):
        calls.append(dict(params))
        return responses.pop(0)
    return get, calls


def test_work_key():
    assert openalex.work_key("https://openalex.org/W123") == "W123"
    assert openalex.work_key("W9") == "W9"
    assert openalex.work_key("A12") == "" and openalex.work_key(None) == "" and openalex.work_key("Wx") == ""


def test_snapshot_work_ids_default_to_catalogue_and_dedupe():
    recs = [
        {"in_catalog": True, "works": [{"ids": {"openalex": "https://openalex.org/W10"}},
                                       {"ids": {"openalex": "W2"}}, {"ids": {}}, {}]},
        {"in_catalog": True, "works": [{"ids": {"openalex": "W2"}}]},
        {"in_catalog": False, "works": [{"ids": {"openalex": "W5"}}]},
    ]
    assert openalex.snapshot_work_ids(recs, False) == ["W2", "W10"]
    assert openalex.snapshot_work_ids(recs, True) == ["W2", "W5", "W10"]


def test_batch_uses_or_filter_and_retries_only_server_errors(monkeypatch):
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    get, calls = fake_get([Resp(503), Resp(200, {"results": [{"id": "W1"}]})])
    assert openalex.fetch_batch(["W1", "W2"], get) == [{"id": "W1"}]
    assert calls[0]["filter"] == "ids.openalex:W1|W2" and len(calls) == 2
    get, _ = fake_get([Resp(401)])
    try:
        openalex.fetch_batch(["W1"], get)
    except RuntimeError as exc:
        assert str(exc) == "openalex_http_401"
    else:
        raise AssertionError("expected an error")


def test_fetch_all_caches_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    keys = [f"W{i}" for i in range(1, 121)]
    get, calls = fake_get([Resp(200, {"results": [{"id": f"https://openalex.org/W{i}"} for i in range(1, 51)]}),
                           Resp(200, {"results": []}),
                           Resp(200, {"results": [{"id": "https://openalex.org/W120"}]})])
    summary = openalex.fetch_all(keys, tmp_path, get, log=lambda m: None)
    assert summary == {"works": 120, "batches": 3, "fetched": 3, "cached": 0}
    again = openalex.fetch_all(keys, tmp_path, lambda *a, **k: 1 / 0, log=lambda m: None)
    assert again["cached"] == 3 and again["fetched"] == 0
    works = openalex.load_works(tmp_path)
    assert len(works) == 51 and "W120" in works


def test_turkish_institution_ids_and_institution_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    works = {"W1": {"authorships": [{"institutions": [{"id": "https://openalex.org/I20", "country_code": "TR"},
                                                       {"id": "https://openalex.org/I5", "country_code": "US"}]}]}}
    recs = [{"affiliation": {"openalex": {"institutions": [{"id": "https://openalex.org/I3", "country_code": "TR"}]}}}]
    assert openalex.turkish_institution_ids(works, recs) == ["I3", "I20"]
    get, calls = fake_get([Resp(200, {"results": [{"id": "https://openalex.org/I3", "geo": {"city": "Ankara"}}]})])
    openalex.fetch_all(["I3"], tmp_path, get, log=lambda m: None, api=openalex.API_INSTITUTIONS,
                       fields=openalex.INSTITUTION_FIELDS, id_filter="openalex")
    assert calls[0]["filter"] == "openalex:I3"
    assert openalex.load_works(tmp_path, openalex.institution_key)["I3"]["geo"]["city"] == "Ankara"


def test_group_counts_single_page_and_subfield_split(monkeypatch):
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    get, calls = fake_get([
        Resp(200, {"group_by": [{"key": "https://openalex.org/T1", "key_display_name": "A", "count": 5}]}),
        Resp(200, {"group_by": [{"key": "https://openalex.org/T2", "key_display_name": "B", "count": 7}]}),
    ])
    out = openalex.fetch_topic_baseline("publication_year:2000-2025", ["1306", "1312"], get)
    assert out == {"T1": {"name": "A", "count": 5}, "T2": {"name": "B", "count": 7}}
    assert calls[0]["filter"] == "publication_year:2000-2025,primary_topic.subfield.id:1306"
    assert "cursor" not in calls[0] and calls[0]["group_by"] == "primary_topic.id"
    full, _ = fake_get([Resp(200, {"group_by": [{"key": f"T{i}", "count": 1} for i in range(200)]})])
    try:
        openalex.fetch_group_counts("x", full)
    except RuntimeError as exc:
        assert str(exc) == "group_by_page_full"
    else:
        raise AssertionError("a full page must fail loudly")
