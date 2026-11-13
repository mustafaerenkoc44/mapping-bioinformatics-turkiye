import json

from mbt import figures


def test_tr_title():
    assert figures.tr_title("ACIBADEM MEHMET ALİ AYDINLAR ÜNİVERSİTESİ") == "Acıbadem Mehmet Ali Aydınlar Üniversitesi"
    assert figures.tr_title("BURSA ULUDAĞ ÜNİVERSİTESİ") == "Bursa Uludağ Üniversitesi"
    assert figures.tr_title("IĞDIR ÜNİVERSİTESİ") == "Iğdır Üniversitesi"


def test_city_assignment_uses_nearest_anchor():
    import pandas as pd
    nodes = pd.DataFrame({"lat": [41.0, 39.9, 30.0], "lon": [29.0, 32.8, 50.0]})
    unis = pd.DataFrame({"city": ["İstanbul", "Ankara"], "lat": [41.05, 39.93], "lon": [28.95, 32.86]})
    assert figures.city_of_points(nodes, unis) == ["İstanbul", "Ankara", "Other"]


def test_anonymous_panels_draw_without_labels(synthetic):
    import matplotlib.pyplot as plt

    from mbt import dataset
    data = dataset.load(*synthetic)
    fig, axes = plt.subplots(1, 5)
    figures.family_trees(axes[0], data)
    figures.network_periods(list(axes[1:]), data)
    texts = [t.get_text() for ax in axes for t in ax.texts]
    assert not any("PERSON" in t for t in texts)          # no names on any panel
    assert all(t.startswith("By ") or t.startswith("C  ") for t in [ax.get_title() for ax in axes[1:]])
    plt.close(fig)
