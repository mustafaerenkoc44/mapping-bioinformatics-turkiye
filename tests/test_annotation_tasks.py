import json

from mbt import annotation_tasks as at
from mbt.dataset import Data


def _work(source, title, year=2020, type_="article", doi=None):
    return {"source": source, "title": title, "year": year, "type": type_, "venue": "J Test",
            "ids": {"doi": doi} if doi else {}}


def _rec(yok_id, key=None, works=(), in_catalog=True):
    return {"yok_id": str(yok_id), "in_catalog": in_catalog,
            "ids": {"openalex_author_key": f"https://openalex.org/{key}"} if key else {},
            "works": list(works)}


def _data():
    recs = []
    for i in range(1, 61):
        key = f"A50000{i:05d}" if i % 3 else None          # 40 matched, 20 not
        works = [_work("both", f"shared {i}-{j}") for j in range(4)]
        if i % 2:
            works += [_work("yok", f"only {i}-b", 2019, doi="https://doi.org/10.1000/ABC"),
                      _work("yok", f"only {i}-a", 2021), _work("yok", "poster", type_="other")]
        recs.append(_rec(1000 + i, key, works))
    recs.append(_rec(9999, "A5000099999", [_work("yok", "x")] * 9, in_catalog=False))
    recs.append(_rec("not-a-number", "A5000088888"))
    return Data("2026-12-03", {}, {}, recs, {}, 2026)


def test_build_is_seeded_and_matches_the_portal_schema():
    data = _data()
    a, b = at.build(data), at.build(data)
    assert a == b
    assert a["schema"] == "trbio-annotation-tasks/1" and a["snapshot"] == "2026-12-03"
    tasks = {t["key"]: t for t in a["tasks"]}
    assert list(tasks) == ["bio", "areas", "identity", "nonmatch"]
    bio_ids = [i["yok_id"] for i in tasks["bio"]["items"]]
    assert sorted(bio_ids, key=int) == [str(1000 + i) for i in range(1, 61)]   # all members, no outsider
    assert bio_ids != sorted(bio_ids, key=int)                                    # shuffled order
    assert len(tasks["areas"]["items"]) == 50
    assert len(tasks["identity"]["items"]) == 40                                  # population smaller than N
    assert all(at.OPENALEX_RE.fullmatch(i["openalex"]) for i in tasks["identity"]["items"])
    assert all("openalex" not in i for i in tasks["bio"]["items"] + tasks["areas"]["items"])
    assert len({t["seed"] for t in a["tasks"]}) == 4
    assert at.build(data, seed=1) != a


def test_nonmatch_population_and_works():
    data = _data()
    tasks = {t["key"]: t for t in at.build(data)["tasks"]}
    items = tasks["nonmatch"]["items"]
    # matched, >= 5 YOK-side scholarly works and >= 1 YOK-only work: odd i not divisible by 3
    expected = {str(1000 + i) for i in range(1, 61) if i % 2 and i % 3}
    assert {i["yok_id"] for i in items} == expected and len(items) == 20
    works = items[0]["works"]
    assert [w["wid"] for w in works] == ["w1", "w2"]
    assert works[0]["year"] == 2021 and works[1]["doi"] == "10.1000/ABC"
    assert all("poster" not in w["title"] for i in items for w in i["works"])


def test_panel_cap_keeps_full_list_ids(monkeypatch):
    works = [{"wid": f"w{i}", "title": str(i)} for i in range(1, 8)]
    a = at.panel_works(works, 3, seed=5)
    assert a == at.panel_works(works, 3, seed=5) and len(a) == 3
    assert [w["wid"] for w in a] == sorted((w["wid"] for w in a), key=lambda s: int(s[1:]))
    assert at.panel_works(works, 10, seed=5) == works
    monkeypatch.setattr(at, "PANEL_WORKS", 1)
    data = _data()
    payload = at.build(data)
    items = next(t for t in payload["tasks"] if t["key"] == "nonmatch")["items"]
    assert all(len(i["works"]) == 1 for i in items)
    full = at.nonmatch_all(payload, data)
    assert [f["yok_id"] for f in full] == [i["yok_id"] for i in items]
    for item, whole in zip(items, full):
        assert len(whole["works"]) == 2 and item["works"][0] in whole["works"]
    s = at.summary(payload, data)["tasks"]["nonmatch"]
    assert (s["works"], s["works_all"], s["members_capped"]) == (20, 40, 20)


def test_clean_doi():
    assert at.clean_doi("https://doi.org/10.1000/x y") == ""
    assert at.clean_doi("doi:10.1000/xyz") == "10.1000/xyz"
    assert at.clean_doi("javascript:alert(1)") == ""


def test_summary_has_counts_only():
    data = _data()
    payload = at.build(data)
    s = at.summary(payload, data)
    assert s["tasks"]["bio"] == {"seed": at.SEED, "population": 60, "items": 60}
    assert s["tasks"]["nonmatch"]["works"] == 40
    text = json.dumps(s)
    assert "1001" not in text and "A5000" not in text and "only" not in text
