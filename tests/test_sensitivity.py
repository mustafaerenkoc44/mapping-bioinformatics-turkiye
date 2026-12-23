from mbt import dataset, sensitivity


def test_yok_mentions_bio():
    assert sensitivity.yok_mentions_bio({"research_areas": {"yok_expertise_keywords": ["Biyoenformatik"]}})
    assert sensitivity.yok_mentions_bio({"research_areas": {"yok": ["Bioinformatics and genomics"]}})
    assert not sensitivity.yok_mentions_bio({"research_areas": {"yok": ["Biyoloji"]}})


def test_article_ratio_ignores_proceedings_and_excluded():
    flags = [{"kind": "article", "bio": True, "excluded": False}, {"kind": "article", "bio": False, "excluded": False},
             {"kind": "article", "bio": True, "excluded": True}, {"kind": "proceedings", "bio": True, "excluded": False}]
    assert sensitivity.article_ratio_pct({}, flags) == 50.0


def test_variants_are_subsets_and_headlines_run(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    v = sensitivity.variants(data)
    assert v["baseline"] == {"1", "2", "3"}
    assert all(s <= v["baseline"] for s in v.values())
    assert v["article_10pct_rule"] == {"1", "2"}          # member 3 has no bioinformatics article
    sub = sensitivity.with_members(data, {"1", "2"})
    assert len(sub.catalogue) == 2 and len(data.catalogue) == 3
    summary = sensitivity.run(data, tmp_path / "sensitivity")
    assert summary["baseline"]["members"] == 3 and summary["article_10pct_rule"]["members"] == 2


def test_ratio_rule_for_all_has_no_field_exemption(synthetic):
    data = dataset.load(*synthetic)
    assert sensitivity.variants(data)["ratio_10pct_all"] == {"1", "2", "3"}     # every fixture member has 40%
    rec = next(r for r in data.records if r["yok_id"] == "1")
    rec["bio"]["bio_ratio_pct"] = 9.9
    rec["research_areas"] = {"yok": ["Biyoinformatik"]}
    data._people = None
    v = sensitivity.variants(data)
    assert v["ratio_10pct_all"] == {"2", "3"}                 # below 10% even though the fields name bioinformatics
    assert "1" in v["article_10pct_rule"]                     # the article-only rule keeps the exemption
    rec["bio"]["bio_ratio_pct"] = 10.0
    data._people = None
    assert "1" in sensitivity.variants(data)["ratio_10pct_all"]


def test_lead_author_variant_uses_the_member_position(synthetic):
    data = dataset.load(*synthetic)
    # fixture: member 1 is the first author of W2; member 2 the first author of W3; member 3 has no bio work
    assert sensitivity.variants(data)["lead_author"] == {"1", "2"}


def test_author_position_and_lead_rule():
    def auth(a, pos=None):
        return {"author": {"id": f"https://openalex.org/{a}"}, **({"author_position": pos} if pos else {})}
    assert sensitivity.author_position([auth("A1", "first")], "A1") == "sole"
    assert sensitivity.author_position([auth("A9", "first"), auth("A1", "middle"), auth("A8", "last")], "A1") == "middle"
    assert sensitivity.author_position([auth("A9"), auth("A8"), auth("A1")], "A1") == "last"   # order when missing
    assert sensitivity.author_position([auth("A9", "first")], "A1") == ""
    assert sensitivity.author_position([auth("A9", "first")], "") == ""
    rec = {"ids": {"openalex_author_key": "A1"}, "works": [{"ids": {"openalex": "W1"}}, {"ids": {"openalex": "W2"}}]}
    flags = [{"bio": True, "kind": "article", "excluded": False}, {"bio": False, "kind": "article", "excluded": False}]
    middle = {"W1": {"authorships": [auth("A9", "first"), auth("A1", "middle"), auth("A8", "last")]},
              "W2": {"authorships": [auth("A1", "first"), auth("A8", "last")]}}
    assert not sensitivity.leads_a_bio_work(rec, flags, middle)       # first author only of a non-bio work
    last = dict(middle, W1={"authorships": [auth("A9", "first"), auth("A1", "last")]})
    assert sensitivity.leads_a_bio_work(rec, flags, last)
    assert not sensitivity.leads_a_bio_work(rec, flags, {})               # not in OpenAlex


def test_identity_supported_needs_an_openalex_author_and_half_overlap():
    def rec(sources, author="A1"):
        return {"ids": {"openalex_author_key": author} if author else {},
                "works": [{"type": "article", "source": s} for s in sources]}
    assert sensitivity.identity_supported(rec(["both", "yok"]))                 # exactly half
    assert not sensitivity.identity_supported(rec(["both", "yok", "yok"]))
    assert sensitivity.identity_supported(rec(["both", "openalex", "openalex"]))  # OpenAlex-only works do not count
    assert not sensitivity.identity_supported(rec(["openalex"]))               # no YOK-listed work
    assert not sensitivity.identity_supported(rec(["both", "both"], author=None))


def test_identity_variant_and_extra_network_measures(synthetic, tmp_path):
    data = dataset.load(*synthetic)
    assert sensitivity.variants(data)["identity_overlap_50pct"] == set()        # the fixture's works carry no source
    summary = sensitivity.run(data, tmp_path / "sensitivity")
    assert summary["identity_overlap_50pct"]["members"] == 0
    base = summary["baseline"]
    assert {"clustering", "modularity", "same_university_obs_pct", "broker_betweenness_share_pct"} <= set(base)
