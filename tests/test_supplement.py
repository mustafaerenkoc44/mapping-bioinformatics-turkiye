import pandas as pd

from mbt import supplement


def test_escape_and_raw_cells():
    assert supplement.esc("50% & more_x") == r"50\% \& more\_x"
    assert supplement.esc(supplement.RAW + r"\url{a_b}") == r"\url{a_b}"
    assert supplement.esc(float("nan")) == ""


def test_rca_keeps_stable_top_and_bottom():
    df = pd.DataFrame({"topic": list("ABCDE"), "name": list("abcde"), "works": [9, 9, 2, 9, 9],
                       "share_pct": [1, 2, 3, 4, 5], "baseline_share_pct": [1] * 5,
                       "rca": [5.0, 4.0, 99.0, 0.5, 2.0], "stable": [True, True, False, True, True]})
    out = supplement.rca(df, n_top=1, n_bottom=1)
    assert list(out["OpenAlex topic"]) == ["a", "d"]          # unstable C excluded


def test_table_renders_long_and_short():
    df = pd.DataFrame({"x": ["a"], "y": [1]})
    short = supplement.table("tab:t", "Cap", df, "lr")
    assert r"\begin{table}" in short and r"\label{tab:t}" in short
    long = supplement.table("tab:l", "Cap", df, "lr", long=True)
    assert r"\begin{longtable}" in long and r"\endhead" in long


def test_sensitivity_table_is_transposed_with_readable_labels():
    s = pd.DataFrame({"variant": ["baseline", "min_score_400"], "members": [264, 108], "universities": [99, 50],
                      "gini_universities": [0.4171, 0.388], "big_three_share_pct": [58.0, 63.0],
                      "computational_pct": [45.8, 45.4], "life_science_pct": [31.4, 29.6], "isolates_pct": [22.7, 11.1],
                      "components": [70, 19], "lcc_share_pct": [65.2, 75.0], "international_works_pct": [53.9, 57.2]})
    out = supplement.sensitivity_table(s)
    assert len(out) == 10 and list(out.iloc[0, 1:]) == ["264", "108"] and out.iloc[2, 1] == "0.417"
    assert supplement.esc(out.columns[1]) == "Catalogue"


def test_blank_repeats_keeps_first_row_of_each_group():
    df = pd.DataFrame({"area": ["a", "a", "b", "b", "b"], "x": range(5)})
    assert list(supplement.blank_repeats(df, "area")["area"]) == ["a", "", "b", "", ""]


def test_generated_text_has_no_raw_non_ascii():
    """Step 68: under XeTeX the 8-bit T1 fonts dropped the dotted capital I and the typographic
    apostrophe ("TUBTAK", "Behcets"); the generator now writes LaTeX escapes that work in every engine."""
    assert supplement.esc("T\u00dcB\u0130TAK") == r'T\"UB\.ITAK'
    assert supplement.esc("Beh\u00e7et\u2019s") == r"Beh\c{c}et's"
    out = supplement.table("tab:x", "Y\u00d6K records, T\u00fcrkiye", pd.DataFrame({"F": ["T\u00dcSEB"]}), "l")
    assert out.isascii() and r'Y\"OK' in out


def test_committed_supplement_tables_are_ascii():
    from pathlib import Path

    import pytest

    path = Path(__file__).resolve().parents[1] / "paper-bib" / "supp_tables.tex"
    if not path.exists():   # the server's code copy (ops/sync_code.sh) carries no paper sources
        pytest.skip("paper sources absent")
    text = path.read_text(encoding="utf-8")
    assert text.isascii(), sorted({ch for ch in text if ord(ch) > 127})
