import hashlib
import types

from mbt import portal_bridge as pb


def fake_br():
    br = types.SimpleNamespace()
    br.BOOK_TYPES = {"book", "book-chapter"}
    br.ARTICLE_TYPES = {"article", "review"}
    br.PROCEEDINGS_TYPES = {"proceedings"}
    br.as_str = lambda v: v.strip() if isinstance(v, str) else ""
    br.as_list = lambda v: v if isinstance(v, list) else []
    br.safe_int = lambda v: int(v) if str(v).isdigit() else None
    br.is_plausible_pub_year = lambda y: 1900 <= y <= 2100
    br.is_conference_like_venue = lambda v: "conference" in v.lower()
    br.is_excluded_turkish_venue_text = lambda v: "dergisi" in v.lower()
    br.is_excluded_turkish_bio_title = lambda v: v.lower().startswith("biyoinformatik")
    br.normalize_venue_name = lambda v: v.lower()
    br.match_keywords = lambda text, kw: {k for k in kw if k in text.lower()}
    return br


class JQ:
    is_loaded = True

    def lookup(self, issn_list, title, year):
        return "Q1" if issn_list else None


def classify(work, j_inc=frozenset(), j_exc=frozenset()):
    return pb.classify_work(work, fake_br(), {"genom"}, set(j_inc), set(j_exc), JQ())


def test_kinds():
    assert classify({"type": "book"})["kind"] == "book"
    assert classify({"type": "dataset"})["kind"] == "other"
    assert classify({"type": "article", "venue": "Intl Conference on X"})["kind"] == "proceedings"
    assert classify({"type": "proceedings"})["kind"] == "proceedings"


def test_bio_sources_and_exclusions():
    assert classify({"type": "article", "title": "Genome assembly", "issn": ["1"], "year": 2020}) == \
        {"kind": "article", "excluded": False, "bio": True, "quartile": "Q1"}
    assert classify({"type": "article", "title": "x", "venue": "Genomics"})["bio"] is True
    assert classify({"type": "article", "title": "x", "venue": "Genomics"}, j_exc={"genomics"})["bio"] is False
    assert classify({"type": "article", "title": "x", "venue": "Plain"}, j_inc={"plain"})["bio"] is True
    assert classify({"type": "article", "title": "x", "yok_tags": ["genom"]})["bio"] is True
    assert classify({"type": "article", "title": "genome", "venue": "Tıp Dergisi"})["excluded"] is True
    assert classify({"type": "article", "title": "Biyoinformatik yöntemler"})["bio"] is False


def test_counts_from_flags():
    flags = [{"bio": True, "kind": "article"}, {"bio": True, "kind": "proceedings"},
             {"bio": False, "kind": "article"}, {"bio": True, "kind": "book"}]
    assert pb.counts_from_flags(flags) == {"bio_articles": 1, "bio_proceedings": 1}


def test_input_digests_hash_present_inputs_and_mark_absent_ones(tmp_path):
    (tmp_path / "data" / "scopus").mkdir(parents=True)
    (tmp_path / "data" / "scoring_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "scopus" / "sjr_yearly.json").write_bytes(b"[]")
    digests = pb.input_digests(tmp_path)
    assert set(digests) == set(pb.INPUT_FILES)
    assert digests["scoring_config.json"] == hashlib.sha256(b"{}").hexdigest()
    assert digests["scopus/sjr_yearly.json"] == hashlib.sha256(b"[]").hexdigest()
    assert digests["journal_overrides.json"] is None
