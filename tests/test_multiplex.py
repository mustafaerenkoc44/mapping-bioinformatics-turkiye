"""Extended network (editor's comment 4) on a small invented catalogue."""
import gzip
import hashlib
import io
import json
from collections import Counter

from mbt import dataset, multiplex, snapshot


def _person(yok_id, works, projects=(), theses=(), phd_title=""):
    profile = {"projects": list(projects)}
    if phd_title:
        profile["education_history"] = [{"degree": "Doktora", "university": "UNI 0", "year_range": "2010 - 2015",  # noqa
                                         "thesis_title": phd_title}]
    return snapshot.clean_record({
        "_id": yok_id, "ids": {"yok_id": yok_id, "openalex_author_key": f"A{yok_id}"},
        "personal": {"full_name": f"PERSON {yok_id}", "title": "PROFESÖR"},  # noqa
        "affiliation": {"yok": {"university": f"UNI {int(yok_id) % 2}", "faculty": "F", "department": "D"}},
        "bio": {"total_score": 300, "last5_score": 50, "bio_ratio_pct": 40.0}, "yok_profile": profile,
        "supervised_theses": list(theses), "works": works,
    }, True)


def _w(year, title, oa):
    return {"year": year, "title": title, "type": "article", "source": "both", "ids": {"openalex": oa}}


def _data(tmp_path):
    flag = {"bio": True, "kind": "article", "excluded": False, "quartile": None}
    recs = [
        _person("11", [_w(2022, "Joint genome paper", "W100")],
                theses=[{"level": "Doktora", "student_name": "PERSON 13", "title": "Deep learning for proteins",  # noqa
                         "year": "2015", "university": "UNI 0"}]),
        _person("12", [_w(2022, "Joint genome paper", "W100")],
                theses=[{"level": "Yüksek Lisans", "student_name": "Student X", "title": "Variant calling in cattle",  # noqa
                         "year": "2020", "university": "UNI 0"}]),
        _person("13", [_w(2019, "Protein language models", "W300")],
                projects=[{"title": "P1", "project_type": "TÜBİTAK", "authors": ["PERSON 14", "Someone Else"]}],  # noqa
                phd_title="Deep learning for proteins"),
        _person("14", [_w(2021, "Cattle genomes", "W500")],
                theses=[{"level": "Yüksek Lisans", "student_name": "STUDENT X", "title": "Variant calling in cattle.",  # noqa
                         "year": "2020", "university": "UNI 0"}]),
    ]
    snap = tmp_path / "snapshots" / "t"
    snapshot.write_snapshot(recs, snap, {"label": "t", "scoring_config": {"min_score": 200}})
    derived = tmp_path / "derived" / "t"
    derived.mkdir(parents=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for r in recs:
            gz.write(json.dumps({"yok_id": r["yok_id"], "flags": [flag], "scored": True}).encode() + b"\n")
    (derived / "work_flags.jsonl.gz").write_bytes(raw.getvalue())
    (derived / "work_flags.manifest.json").write_text(json.dumps(
        {"ref_year": 2026, "work_flags_sha256": hashlib.sha256(raw.getvalue()).hexdigest()}))
    oa = tmp_path / "openalex" / "works" / "t"
    oa.mkdir(parents=True)
    auth = lambda *ks: [{"author": {"id": f"https://openalex.org/A{k}"}, "institutions": [{"country_code": "TR"}]}  # noqa
                        for k in ks]
    with gzip.open(oa / "batch.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"requested": [], "works": [{"id": "https://openalex.org/W100", "authorships": auth(11, 12)},
                                              {"id": "https://openalex.org/W300", "authorships": auth(13)},
                                              {"id": "https://openalex.org/W500", "authorships": auth(14)}]}, fh)
    return dataset.load(snap, derived, oa)


def test_layers(tmp_path):
    data = _data(tmp_path)
    assert multiplex.project_pairs(data) == Counter({("13", "14"): 1})
    assert multiplex.advisor_pairs(data) == Counter({("11", "13"): 1})
    assert multiplex.coadvisor_pairs(data.catalogue) == Counter({("12", "14"): 1})
    assert multiplex.member_works(data) == {"11": {"W100"}, "12": {"W100"}, "13": {"W300"}, "14": {"W500"}}


def test_funding_pairs_leave_out_generic_awards():
    works_of = {"a": {"W1"}, "b": {"W2"}, "c": {"W3"}}
    awards = {"W1": ["G1", "G9"], "W2": ["G1", "G9"], "W3": ["G9"]}
    pairs, info = multiplex.funding_pairs(works_of, awards, max_members=2)
    assert pairs == Counter({("a", "b"): 1})
    assert info == {"awards": 2, "awards_shared": 1, "awards_left_out_generic": 1}


def test_run_compares_copublication_with_the_extended_network(tmp_path):
    data = _data(tmp_path)
    s = multiplex.run(data, tmp_path / "out", awards={"W300": ["G1"], "W500": ["G1"]},
                      details={"G1": {"award_id": "118E001", "outputs": 3}}, with_small_world=False)
    assert s["layers"]["copub"]["edges"] == 1
    assert s["layers"]["funding"] == {"edges": 1, "members_with_tie": 2, "also_copub_pct": 0.0, "new_vs_copub": 1}
    assert s["copub_isolates"] == 2 and s["copub_isolates_tied_in_extended"] == 2
    m = s["measures"]
    assert m["copub"]["edges"] == 1 and m["extended"]["edges"] == 4     # 11-12, 13-14, 11-13, 12-14
    assert m["extended"]["lcc_share_pct"] == 100.0 and m["copub"]["lcc_share_pct"] == 50.0
    assert set(m) == {"copub", "copub+project", "copub+funding", "copub+advisor", "copub+coadvisor", "extended"}
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir())
    assert "PERSON" not in text and '"11"' not in text


def test_run_without_awards_reports_the_funding_layer_missing(tmp_path):
    data = _data(tmp_path)
    s = multiplex.run(data, tmp_path / "out", with_small_world=False)
    assert s["funding"] == {"available": False} and "copub+funding" not in s["measures"]
    s = multiplex.run(data, tmp_path / "out2", awards={"W300": ["G1"]}, with_small_world=False)
    assert s["funding"]["available"] is False and "details" in s["funding"]["reason"]


def test_generic_award_ids_and_specific_awards():
    for generic in ("2210C", "BIDEB 2214A", "TUBITAK-1001", "TUBITAK, 2211C", "2219-2015", "H2020", "RFO 2022",
                    "YLSY 2020", "TUBA-GEBIP2017", "100/2000", "HORIZON-HLTH-2021-DISEASE-04", "ANR-10-IAHU-01", "", None):
        assert multiplex.generic_award_id(generic), generic
    for specific in ("118C270", "TUBITAK 115Z 123", "DEU-BAP-2016/142", "FBA-2018-3532", "2024/110", "R01GM088823",
                     "952346", "BB/K011138/1", "ERC-2015-StG-679001", "A21777", "16-MUH-095 BAP", "IG 4148"):
        assert not multiplex.generic_award_id(specific), specific
    assert multiplex.specific_award({"award_id": "118C270", "outputs": 20})
    assert not multiplex.specific_award({"award_id": "118C270", "outputs": 21})
    assert not multiplex.specific_award({"award_id": "118C270", "outputs": None})
    works_of = {"a": {"W1"}, "b": {"W2"}, "c": {"W3"}}
    awards = {"W1": ["G1", "G2", "G3"], "W2": ["G1", "G2", "G3"], "W3": ["G2"]}
    details = {"G1": {"award_id": "118E001", "outputs": 4}, "G2": {"award_id": "2211-A", "outputs": 4}}
    pairs, info = multiplex.funding_pairs(works_of, awards, details)
    assert pairs == Counter({("a", "b"): 1})
    assert info == {"awards": 3, "awards_shared": 1, "awards_left_out_generic": 0,
                    "awards_left_out_not_specific": 1, "awards_without_details": 1}
    assert multiplex.shared_awards(works_of, awards) == {"G1", "G2", "G3"}


def test_fetch_award_details_resumes(tmp_path, monkeypatch):
    from mbt import recall
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    monkeypatch.setattr(multiplex.time, "sleep", lambda s: None)
    monkeypatch.setattr(multiplex, "AWARD_BATCH", 1)
    calls = []

    class R:
        def __init__(self, code, body=None):
            self.status_code, self._b = code, body

        def json(self):
            return self._b

    def get(url, params, timeout):
        calls.append(params["filter"])
        gid = params["filter"].split(":")[1]
        if gid == "G3":
            return R(403)
        return R(200, {"results": [{"id": f"https://openalex.org/{gid}", "funder": {"display_name": "F"},
                                    "funder_award_id": "118E00" + gid[-1], "funded_outputs_count": 2}]})

    out = multiplex.fetch_award_details({"G1", "G2", "G3"}, get, tmp_path, "t")
    assert out == {"awards": 3, "with_details": 2, "remaining": 1, "stopped_by": "openalex_http_403"}
    d = multiplex.read_awards_cache(tmp_path / "t_details.json.gz")["details"]
    assert d["G1"] == {"funder": "F", "award_id": "118E001", "outputs": 2, "type": None}
    calls.clear()
    multiplex.fetch_award_details({"G1", "G2", "G3"}, get, tmp_path, "t")
    assert calls == ["id:G3"]


def test_fetch_awards_resumes_and_stops_on_refusal(tmp_path, monkeypatch):
    from mbt import recall
    monkeypatch.setattr(recall.time, "sleep", lambda s: None)
    monkeypatch.setattr(multiplex.time, "sleep", lambda s: None)
    monkeypatch.setattr(multiplex, "AWARD_BATCH", 1)
    calls = []

    class R:
        def __init__(self, code, body=None):
            self.status_code, self._b = code, body

        def json(self):
            return self._b

    def get(url, params, timeout):
        calls.append(params["filter"])
        if params["filter"].endswith("W3"):
            return R(403)
        wid = params["filter"].split(":")[1]
        return R(200, {"results": [{"id": f"https://openalex.org/{wid}",
                                    "awards": [{"id": "https://openalex.org/G7"}] if wid == "W1" else []}]})

    out = multiplex.fetch_awards({"W1", "W2", "W3"}, get, tmp_path, "t", log=lambda m: None)
    assert out == {"works": 2, "works_with_awards": 1, "remaining": 1, "stopped_by": "openalex_http_403"}
    assert multiplex.read_awards_cache(tmp_path / "t.json.gz")["awards"] == {"W1": ["G7"]}
    calls.clear()
    multiplex.fetch_awards({"W1", "W2", "W3"}, get, tmp_path, "t", log=lambda m: None)
    assert calls == ["ids.openalex:W3"]                                        # resumes with the missing work
