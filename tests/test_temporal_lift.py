"""Temporal topic-similarity lift (editor's comment 6) on a small invented catalogue."""
import gzip
import hashlib
import io
import json

from mbt import dataset, layers, network, snapshot

TOPICS = {"11": "T1", "12": "T1", "13": "T2", "14": "T2", "15": "T3", "16": "T4", "17": "T5", "18": "T6"}


def _person(yok_id, works):
    return snapshot.clean_record({
        "_id": yok_id, "ids": {"yok_id": yok_id, "openalex_author_key": f"A{yok_id}"},
        "personal": {"full_name": f"PERSON {yok_id}", "title": "PROFESÖR"},  # noqa
        "affiliation": {"yok": {"university": f"UNI {yok_id}", "faculty": "F", "department": "D"}},
        "bio": {"total_score": 300, "last5_score": 50, "bio_ratio_pct": 40.0}, "yok_profile": {}, "works": works,
    }, True)


def _build(tmp_path, *, after_pair=("11", "12"), before_pair=None):
    recs, flags, oa_works = [], {}, []
    for yid, topic in TOPICS.items():
        works = [{"year": 2015, "title": f"solo {yid}", "type": "article", "ids": {"openalex": f"W{yid}"}}]
        oa_works.append({"id": f"https://openalex.org/W{yid}", "primary_topic": {"id": topic},
                         "authorships": [{"author": {"id": f"https://openalex.org/A{yid}"}}]})
        if yid in after_pair:
            works.append({"year": 2022, "title": "joint later", "type": "article", "ids": {"openalex": "W900"}})
        if before_pair and yid in before_pair:
            works.append({"year": 2018, "title": "joint earlier", "type": "article", "ids": {"openalex": "W800"}})
        recs.append(_person(yid, works))
        flags[yid] = [{"bio": True, "kind": "article", "excluded": False, "quartile": None} for _ in works]
    oa_works.append({"id": "https://openalex.org/W900", "primary_topic": {"id": "T9"},
                     "authorships": [{"author": {"id": f"https://openalex.org/A{y}"}} for y in after_pair]})
    if before_pair:
        oa_works.append({"id": "https://openalex.org/W800", "primary_topic": {"id": "T8"},
                         "authorships": [{"author": {"id": f"https://openalex.org/A{y}"}} for y in before_pair]})
    snap = tmp_path / "snapshots" / "t"
    snapshot.write_snapshot(recs, snap, {"label": "t", "scoring_config": {"min_score": 200}})
    derived = tmp_path / "derived" / "t"
    derived.mkdir(parents=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for k in sorted(flags):
            gz.write(json.dumps({"yok_id": k, "flags": flags[k], "scored": True}).encode() + b"\n")
    (derived / "work_flags.jsonl.gz").write_bytes(raw.getvalue())
    (derived / "work_flags.manifest.json").write_text(json.dumps(
        {"ref_year": 2026, "work_flags_sha256": hashlib.sha256(raw.getvalue()).hexdigest()}))
    oa = tmp_path / "openalex" / "works" / "t"
    oa.mkdir(parents=True)
    with gzip.open(oa / "batch.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"requested": [], "works": oa_works}, fh)
    data = dataset.load(snap, derived, oa)
    return data, network.work_members(data, data.oa_works())


def test_similar_unconnected_pair_that_coauthors_later_gives_lift(tmp_path):
    data, works = _build(tmp_path)
    r = layers.temporal_lift(data, works, cutoff=2020, tops=(0.05, 0.10))
    assert r["members_with_topics"] == 8 and r["unconnected_pairs"] == 28
    assert r["pairs_coauthoring_after"] == 1 and abs(r["base_rate_pct"] - 100 / 28) < 0.01
    top5, top10 = r["tops"]
    assert (top5["pairs"], top5["new_coauthor_pairs"]) == (1, 1) and top5["lift"] == 28.0
    assert top10["pairs"] == 3 and top10["new_coauthor_pairs"] == 1
    assert r["auc_unconnected_pairs"] > 0.9
    # only the T1 pair (11, 12) and the T2 pair (13, 14) share a topic
    assert r["zero_similarity_pct"] == round(100 * 26 / 28, 1) and r["new_pairs_with_zero_similarity"] == 0
    # the later joint work does not leak into the topic vectors (cutoff)
    ids, vec = layers.topic_vectors(data, max_year=2020)
    assert len(ids) == 8 and vec.shape[1] == 6


def test_pairs_already_connected_before_the_cutoff_are_dropped(tmp_path):
    data, works = _build(tmp_path, before_pair=("13", "14"))
    r = layers.temporal_lift(data, works, cutoff=2020, tops=(0.05,))
    assert r["unconnected_pairs"] == 27


def test_dissimilar_pair_gives_no_lift(tmp_path):
    data, works = _build(tmp_path, after_pair=("15", "16"))
    r = layers.temporal_lift(data, works, cutoff=2020, tops=(0.05,))
    assert r["tops"][0]["new_coauthor_pairs"] == 0 and r["tops"][0]["lift"] == 0.0
    assert r["new_pairs_with_zero_similarity"] == 1
