import math

from mbt import dataset, identity


def test_overlap_counts_only_scholarly_works():
    rec = {"works": [{"type": "article", "source": "both"}, {"type": "article", "source": "yok"},
                     {"type": "proceedings", "source": "both"}, {"type": "book", "source": "yok"},
                     {"type": "article", "source": "openalex"}]}
    o = identity.overlap(rec)
    assert (o["both"], o["yok_only"], o["openalex_only"], o["yok_side"]) == (2, 1, 1, 3)
    assert abs(o["overlap"] - 2 / 3) < 1e-9
    assert math.isnan(identity.overlap({"works": []})["overlap"])


def test_run_on_synthetic(synthetic, tmp_path):
    summary = identity.run(dataset.load(*synthetic), tmp_path / "identity")
    assert summary["members"] == 3 and summary["with_openalex_author"] == 3
