from mbt import dataset, release


def test_pseudonyms_are_keyed_and_stable():
    a = release.pseudonym("999999", b"x" * 32)
    assert a == release.pseudonym("999999", b"x" * 32)
    assert a != release.pseudonym("999999", b"y" * 32)
    assert a.startswith("P") and len(a) == 13 and "999999" not in a


def test_release_tables_hold_no_identifiers(synthetic):
    data = dataset.load(*synthetic)
    tables = release.build(data, b"s" * 32)
    assert list(tables["nodes"].columns) == ["node", "culture"]
    assert list(tables["edges"].columns) == ["source", "target", "weight"]
    text = tables["nodes"].to_csv() + tables["edges"].to_csv()
    for secret in ("PERSON", "ORTA", "A1", "W2"):
        assert secret not in text
    assert len(tables["edges"]) == 2
