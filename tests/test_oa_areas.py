"""Area analysis from OpenAlex alone (editor's comment 3) on invented data."""
import gzip
import hashlib
import io
import json
from collections import Counter

from mbt import dataset, oa_areas, snapshot

TOPICS = {"T1": ("Protein Structure and Dynamics", "Molecular Biology"),
          "T2": ("Computational Drug Discovery Methods", "Drug Discovery"),
          "T3": ("Gene expression and cancer classification", "Cancer Research")}


def test_top_labels_share_cap_and_minimum():
    c = Counter({"a": 5, "b": 3, "c": 1, "d": 1})
    assert oa_areas.top_labels(c, 10) == {"a", "b"}                      # c and d below 20%
    assert oa_areas.top_labels(c, 10, max_labels=1) == {"a"}
    assert oa_areas.top_labels(Counter({"a": 2}), 2) == set()            # fewer than MIN_WORKS works


def test_native_and_mapped_labels():
    topics_of = {"m1": Counter({"T1": 3, "T2": 1}), "m2": Counter({"T3": 4})}
    assert oa_areas.native_labels(topics_of, {k: v[1] for k, v in TOPICS.items()}) == {
        "m1": {"Molecular Biology", "Drug Discovery"}, "m2": {"Cancer Research"}}
    table = {"T1": {"Structural bioinformatics"}, "T2": {"Pharmacogenomics & Drug discovery", "Structural bioinformatics"},
             "T3": set()}
    assert oa_areas.mapped_labels(topics_of, table) == {
        "m1": {"Structural bioinformatics", "Pharmacogenomics & Drug discovery"}, "m2": set()}


def test_majority_map_and_table_agreement():
    labellers = {"claude": {"T1": ["Structural bioinformatics"], "T2": ["none"]},
                 "grok": {"T1": ["Structural bioinformatics", "Proteomics"], "T2": ["Pharmacogenomics & Drug discovery"]},
                 "codex": {"T1": ["Structural bioinformatics"], "T2": ["Pharmacogenomics & Drug discovery", "Bogus"]}}
    allowed = ["Structural bioinformatics", "Proteomics", "Pharmacogenomics & Drug discovery"]
    assert oa_areas.majority_map(labellers, allowed) == {"T1": {"Structural bioinformatics"},
                                                         "T2": {"Pharmacogenomics & Drug discovery"}}
    agree = oa_areas.table_agreement(labellers)
    assert agree["claude~grok"] == {"topics": 2, "mean_jaccard": 0.25, "identical_pct": 0.0}
    assert agree["claude~codex"]["identical_pct"] == 50.0


def test_compare_and_crosstab():
    llm = {"a": {"X", "Y"}, "b": {"X"}, "c": set(), "d": {"Z"}}
    other = {"a": {"X"}, "b": {"W"}, "c": {"X"}, "d": {"Z"}}
    out = oa_areas.compare(llm, other)
    assert out["members_labelled_by_both"] == 3
    assert out["precision_vs_llm"] == round(2 / 3, 3) and out["recall_vs_llm"] == 0.5
    assert out["members_sharing_an_area_pct"] == round(200 / 3, 1)
    ct = oa_areas.crosstab({"a": {"X"}, "b": {"X"}, "c": {"Y"}}, {"a": {"S"}, "b": {"S"}, "c": {"T"}}, min_members=2)
    assert ct.to_dict("records") == [{"llm_area": "X", "openalex_subfield": "S", "members": 2, "lift": 1.5}]


def _data(tmp_path):
    def person(yok_id, areas, works):
        return snapshot.clean_record({
            "_id": yok_id, "ids": {"yok_id": yok_id, "openalex_author_key": f"A{yok_id}"},
            "personal": {"full_name": f"PERSON {yok_id}", "title": "PROFESÖR"},  # noqa
            "affiliation": {"yok": {"university": "UNI", "faculty": "Mühendislik Fakültesi",  # noqa
                                    "department": "Bilgisayar Mühendisliği"}},  # noqa
            "bio": {"total_score": 300}, "yok_profile": {}, "research_areas": {"ollama_subfields_en": areas},
            "works": [{"year": 2020, "title": f"t{w}", "type": "article", "source": "both", "ids": {"openalex": w}}
                      for w in works]}, True)
    recs = [person("11", ["Structural bioinformatics"], ["W1", "W2", "W3"]),
            person("12", ["Pharmacogenomics & Drug discovery"], ["W3", "W4", "W5"]),
            person("13", ["Cancer genomics / bioinformatics"], ["W6", "W7", "W8"])]
    topic_of = {"W1": "T1", "W2": "T1", "W3": "T2", "W4": "T2", "W5": "T2", "W6": "T3", "W7": "T3", "W8": "T3"}
    flag = {"bio": True, "kind": "article", "excluded": False, "quartile": None}
    snap = tmp_path / "snapshots" / "t"
    snapshot.write_snapshot(recs, snap, {"label": "t", "scoring_config": {"min_score": 200}})
    derived = tmp_path / "derived" / "t"
    derived.mkdir(parents=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for r in recs:
            gz.write(json.dumps({"yok_id": r["yok_id"], "flags": [flag] * 3, "scored": True}).encode() + b"\n")
    (derived / "work_flags.jsonl.gz").write_bytes(raw.getvalue())
    (derived / "work_flags.manifest.json").write_text(json.dumps(
        {"ref_year": 2026, "work_flags_sha256": hashlib.sha256(raw.getvalue()).hexdigest()}))
    oa = tmp_path / "openalex" / "works" / "t"
    oa.mkdir(parents=True)
    authors = {"W3": [11, 12]}
    works = [{"id": f"https://openalex.org/{w}",
              "authorships": [{"author": {"id": f"https://openalex.org/A{a}"}, "institutions": [{"country_code": "TR"}]}
                              for a in authors.get(w, [11 if w in ("W1", "W2") else 12 if w in ("W4", "W5") else 13])],
              "primary_topic": {"id": f"https://openalex.org/{t}", "display_name": TOPICS[t][0],
                                "subfield": {"display_name": TOPICS[t][1]}, "field": {"display_name": "F"}}}
             for w, t in topic_of.items()]
    with gzip.open(oa / "batch.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"requested": [], "works": works}, fh)
    return dataset.load(snap, derived, oa)


def test_run_native_only_then_with_a_mapping_table(tmp_path):
    data = _data(tmp_path)
    s = oa_areas.run(data, tmp_path / "a", labellers={})
    assert s["mapping"] == {"labellers": [], "available": False} and "mapped" not in s
    assert s["native"]["members_per_label"] == {"Cancer Research": 1, "Drug Discovery": 2, "Molecular Biology": 1}
    topics = (tmp_path / "a" / "topics_to_map.csv").read_text(encoding="utf-8")
    assert "Computational Drug Discovery Methods" in topics
    table = {"T1": ["Structural bioinformatics"], "T2": ["Pharmacogenomics & Drug discovery"],
             "T3": ["Cancer genomics / bioinformatics"]}
    s = oa_areas.run(data, tmp_path / "b", labellers={"claude": table, "grok": table})
    assert s["mapping"]["topics_with_area"] == 3
    assert s["mapped_vs_llm"]["members_labelled_by_both"] == 3
    assert s["mapped_vs_llm"]["members_sharing_an_area_pct"] == 100.0
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "b").iterdir())
    assert "PERSON" not in text
