"""Synthetic snapshot fixture: a handful of invented researchers, no real data."""
import gzip
import hashlib
import io
import json

import pytest

from mbt import snapshot


def person(yok_id, title, uni, faculty, dept, works, in_catalog=True, phd_uni=None, score=300):
    edu = [{"degree": "Doktora", "university": phd_uni, "year_range": "2005-2010"}] if phd_uni else []
    return snapshot.clean_record({
        "_id": yok_id,
        "ids": {"yok_id": yok_id, "openalex_author_key": f"A{yok_id}", "orcid": "0000-0000-0000-000" + yok_id[-1]},
        "personal": {"full_name": f"PERSON {yok_id}", "title": title},
        "affiliation": {"yok": {"university": uni, "faculty": faculty, "department": dept}},
        "bio": {"total_score": score, "last5_score": 50, "bio_ratio_pct": 40.0},
        "yok_profile": {"education_history": edu},
        "works": works,
    }, in_catalog)


def work(year, title="Genome analysis", oa=None, type_="article"):
    return {"year": year, "title": title, "type": type_, "ids": {"openalex": oa} if oa else {}}


def flag(bio=True, kind="article", excluded=False):
    return {"bio": bio, "kind": kind, "excluded": excluded, "quartile": None}


@pytest.fixture
def synthetic(tmp_path):
    recs = [
        person("1", "PROFESÖR", "ORTA DOĞU TEKNİK ÜNİVERSİTESİ", "MÜHENDİSLİK FAKÜLTESİ",  # noqa
               "BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", [work(2005, oa="W1"), work(2012, oa="W2")],
               phd_uni="Stanford University"),
        person("2", "DOÇENT", "KOÇ ÜNİVERSİTESİ", "FEN FAKÜLTESİ", "MOLEKÜLER BİYOLOJİ VE GENETİK BÖLÜMÜ",
               [work(2012, oa="W2"), work(2018, oa="W3", type_="proceedings")], phd_uni="BOĞAZİÇİ ÜNİVERSİTESİ"),
        person("3", "ARAŞTIRMA GÖREVLİSİ", "EGE ÜNİVERSİTESİ", "TIP FAKÜLTESİ", "TEMEL TIP BİLİMLERİ BÖLÜMÜ",
               [work(2020, title="Other topic", oa="W4")]),
        person("4", "PROFESÖR", "BOĞAZİÇİ ÜNİVERSİTESİ", "FEN FAKÜLTESİ", "BİYOLOJİ BÖLÜMÜ",
               [work(2001, oa="W9")], in_catalog=False, score=50),
    ]
    flags = {"1": [flag(), flag()], "2": [flag(), flag(kind="proceedings")], "3": [flag(bio=False)],
             "4": [flag()]}
    snap = tmp_path / "snapshots" / "test"
    snapshot.write_snapshot(recs, snap, {"label": "test", "scoring_config": {"min_score": 200}})
    derived = tmp_path / "derived" / "test"
    derived.mkdir(parents=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for k in sorted(flags):
            gz.write(json.dumps({"yok_id": k, "flags": flags[k], "scored": True}).encode() + b"\n")
    blob = raw.getvalue()
    (derived / "work_flags.jsonl.gz").write_bytes(blob)
    (derived / "work_flags.manifest.json").write_text(json.dumps(
        {"ref_year": 2026, "work_flags_sha256": hashlib.sha256(blob).hexdigest()}))
    oa = tmp_path / "openalex" / "works" / "test"
    oa.mkdir(parents=True)
    def auth(author, country):
        return {"author": {"id": f"https://openalex.org/{author}"},
                "institutions": [{"country_code": country}] if country else []}
    with gzip.open(oa / "batch.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"requested": [], "works": [
            {"id": "https://openalex.org/W2", "authorships": [auth("A1", "TR"), auth("A2", "TR"), auth("A900", "TR")]},
            {"id": "https://openalex.org/W4", "authorships": [auth("A3", "TR"), auth("A1", "TR"), auth("A901", "US")]},
            {"id": "https://openalex.org/W3", "authorships": [auth("A2", "TR"), auth("A902", None)]},
        ]}, fh)
    return snap, derived, oa
