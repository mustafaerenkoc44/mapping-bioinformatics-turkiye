import gzip
import json

import pytest

from mbt import snapshot


def doc(yok_id, **extra):
    base = {
        "_id": yok_id,
        "personal": {"full_name": "AYSE YILMAZ", "email": "a@x.edu.tr", "image_url": "data:..", "title": "DOCENT"},
        "yok_profile": {"email": "a@x.edu.tr", "department_path": "U/F/D"},
        "bio": {"total_score": 300, "text": "free text"},
        "search": {"full_name_folded": "ayse yilmaz"},
        "_profile_edit_revision": 3,
        "works": [{"title": "t", "year": 2020}],
    }
    base.update(extra)
    return base


def test_clean_record_drops_contact_and_internal_fields():
    rec = snapshot.clean_record(doc("7"), True, [{"yok_id": "9", "count": 2, "name": "X"}, {"count": 1}])
    assert rec["yok_id"] == "7" and "_id" not in rec
    assert "email" not in rec["personal"] and "image_url" not in rec["personal"]
    assert "email" not in rec["yok_profile"] and "text" not in rec["bio"]
    assert "search" not in rec and "_profile_edit_revision" not in rec
    assert rec["personal"]["full_name"] == "AYSE YILMAZ"
    assert rec["coauthors_yok"] == [{"yok_id": "9", "count": 2}]
    assert rec["in_catalog"] is True


def test_snapshot_is_deterministic_and_verified(tmp_path):
    recs = [snapshot.clean_record(doc(i), i != "2") for i in ("3", "1", "2")]
    m1 = snapshot.write_snapshot(list(recs), tmp_path / "a", {"label": "x"})
    m2 = snapshot.write_snapshot(list(reversed(recs)), tmp_path / "b", {"label": "x"})
    assert m1["researchers_sha256"] == m2["researchers_sha256"]
    assert (m1["records"], m1["in_catalog"]) == (3, 2)
    loaded = snapshot.load_snapshot(tmp_path / "a")
    assert [r["yok_id"] for r in loaded] == ["1", "2", "3"]


def test_tampered_snapshot_is_rejected(tmp_path):
    snapshot.write_snapshot([snapshot.clean_record(doc("1"), True)], tmp_path / "s", {})
    path = tmp_path / "s" / "researchers.jsonl.gz"
    path.write_bytes(gzip.compress(json.dumps({"yok_id": "1"}).encode()))
    with pytest.raises(ValueError):
        snapshot.load_snapshot(tmp_path / "s")


def test_existing_snapshot_is_never_overwritten(tmp_path):
    snapshot.write_snapshot([], tmp_path / "s", {})
    with pytest.raises(FileExistsError):
        snapshot.write_snapshot([], tmp_path / "s", {})
