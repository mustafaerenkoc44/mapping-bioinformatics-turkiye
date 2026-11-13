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
