import json
from pathlib import Path

import pandas as pd
import pytest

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
    ratio = supplement.sensitivity_table(s.assign(variant=["baseline", "ratio_10pct_all"]))
    assert supplement.esc(ratio.columns[2]) == "\\begin{tabular}[b]{@{}r@{}}10\\% rule\\\\for all\\end{tabular}"


def test_table_column_separation_is_optional():
    df = pd.DataFrame({"A": [1]})
    assert "tabcolsep" not in supplement.table("tab:x", "C", df, "r", long=True)
    for long in (True, False):
        out = supplement.table("tab:x", "C", df, "r", long=long, colsep="4pt")
        assert out.count("\\setlength{\\tabcolsep}{4pt}") == 1
        assert out.index("tabcolsep") < out.index("\\begin{" + ("longtable" if long else "tabular"))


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


def test_revision_tables_from_small_results(tmp_path):
    import pandas as pd

    from mbt import supplement
    r = tmp_path
    for d in ("robustness", "multiplex", "oa_areas", "nonmatch", "recall", "validation"):
        (r / d).mkdir()
    pd.DataFrame([{"source": s, "types": "bio", "window": "all", "large_teams": "kept", "default": s == "both",
                   "edges": 10, "isolates_pct": 20.0, "lcc_share_pct": 50.0, "modularity": 0.8, "small_world_sigma": 2.0,
                   "same_university_obs_pct": 30.0, "same_university_exp_pct": 4.0} for s in ("yok", "both")]
                 ).to_csv(r / "robustness" / "grid.csv", index=False)
    pd.DataFrame([{"network": n, "edges": 10, "isolates_pct": 20.0, "lcc_share_pct": 50.0, "clustering": 0.3,
                   "modularity": 0.8, "small_world_sigma": 2.0, "same_university_obs_pct": 30.0,
                   "same_university_exp_pct": 4.0, "same_culture_obs_pct": 60.0, "same_culture_exp_pct": 33.0}
                  for n in ("copub", "copub+project", "extended")]).to_csv(r / "multiplex" / "measures.csv", index=False)
    pd.DataFrame([{"layer": "copub", "edges": 10, "also_copub_pct": 100.0},
                  {"layer": "project", "edges": 4, "also_copub_pct": 75.0}]).to_csv(r / "multiplex" / "layers.csv", index=False)
    (r / "multiplex" / "summary.json").write_text(json.dumps({"funding": {
        "available": True, "max_award_members": 10, "max_award_outputs": 20, "awards_shared": 7,
        "edges_without_specificity_rule": 30}}))
    lab = {"labelled_members": 5, "labels_per_member": 1.5, "members_per_label": {"A": 3, "B": 2},
           "coauthor_overlap": {"mean_jaccard": 0.3, "null_mean": 0.1, "p_value": 0.001}}
    (r / "oa_areas" / "summary.json").write_text(json.dumps({
        "min_share": 0.2, "max_labels": 3, "min_works": 3, "llm": lab, "native": lab, "mapped": lab,
        "mapping": {"labellers": ["claude", "grok"], "topics": 9, "topics_with_area": 4},
        "mapped_vs_llm": {"precision_vs_llm": 0.5, "recall_vs_llm": 0.3, "members_sharing_an_area_pct": 70.0}}))
    (r / "nonmatch" / "summary.json").write_text(json.dumps({
        "works": 8, "members": 2, "found_in_openalex_pct": 50.0, "labellers": ["claude", "grok"],
        "labelled": {"claude": 8, "grok": 4},
        "rule_reason_pct": {"type_not_covered": 50.0, "oa_other_author": 50.0},
        "label_shares_pct": {"claude": {"type_not_covered": 50.0}, "grok": {"type_not_covered": 25.0}},
        "rule_vs_labeller_agreement_pct": {"claude": 100.0, "grok": 75.0},
        "pairwise": {"claude~grok": {"items": 4, "agreement_pct": 75.0, "kappa": 0.5}}}))
    pd.DataFrame([{"venue": "Bioinformatics", "works": 5, "works_with_tr_affiliation": 3},
                  {"venue": "HIBIT", "works": 0, "works_with_tr_affiliation": 0}]).to_csv(
        r / "recall" / "core_venues_all.csv", index=False)
    pd.DataFrame([{"venue": "Bioinformatics", "works": 3, "works_with_tr_affiliation": 3, "strict_academics": 2, "catalogue": 1,
                   "recorded_not_catalogue": 0, "not_recorded": 1},
                  {"venue": "HIBIT", "works": 0, "works_with_tr_affiliation": 0, "strict_academics": 0, "catalogue": 0,
                   "recorded_not_catalogue": 0, "not_recorded": 0}]).to_csv(r / "recall" / "core_venues_tr.csv", index=False)
    rc = {"years": [2016, 2025], "min_works": 2, "all": {"academics": 2, "catalogue": 1, "recall_catalogue_pct": 50.0}}
    (r / "recall" / "recall_tr.json").write_text(json.dumps({"core_venues": rc, "rsg": {
        "people": 4, "academics": 3, "catalogue": 2, "recall_catalogue_pct": 66.7, "recorded_not_catalogue": 0,
        "not_recorded": 1}}))
    cell = {"samples": 2, "pct": 50.0}
    (r / "validation" / "scores.json").write_text(json.dumps({"community": {
        "label_counts": {"claude": {"yes": 2}, "grok": {"yes": 1}}, "pairwise_kappa": {"claude~grok": 0.4},
        "disagreement": {"split_by": {"stratum": {"catalogue": cell}, "titles_shown": {"25": cell}},
                         "yes_share_by": {n: {"stratum": {"catalogue": cell}, "titles_shown": {"25": cell}}
                                          for n in ("claude", "grok")}}}}))
    text = supplement.build_revision(r)
    for n in range(12, 18):
        assert f"label{{tab:s{n}}}" in text
    assert text.count(r"\resizebox{\linewidth}{!}{%") == 4
    for n, top, bottom in ((13, "Isolates", r"(\%)"), (14, "Labels", "per member"),
                           (16, "All", "works"), (17, "Claude:", r"yes (\%)")):
        block = text.split(f"label{{tab:s{n}}}\n", 1)[1].split(r"\end{table}", 1)[0]
        assert block.startswith("\\setlength{\\tabcolsep}{4pt}\n\\resizebox{\\linewidth}{!}{%\n")
        assert rf"\shortstack{{\textbf{{{top}}}\\\textbf{{{bottom}}}}}" in block
        assert block.rstrip().endswith(r"\end{tabular}}")
    assert "Y\\\"OK" in text and all(ord(ch) < 128 for ch in text)
    assert "(published)" in text and r"Claude (\%)" in text and r"Claude and Grok agree on 75\%" in text
    assert "at most 20 funded works" in text and "(7 awards); keeping only the limit on members would give 30 ties" in text
    assert "of the 4 works both labelled" in text and "Grok labelled 4 of the 8 works" in text
    assert "Panel B" not in text and "tab:s18" not in text        # neither file: the plain table only
    counts = {"title_years": 6, "at_least_1": {"n": 5}, "at_least_2": {"n": 4, "catalog": 2, "other": 1, "absent": 1}}
    (r / "recall" / "hibit.json").write_text(json.dumps({"coverage": {k: counts for k in ("full", "standard", "corrected")}}))
    s16 = supplement.build_revision(r).split("label{tab:s16}")[1].split(r"\end{table}")[0]
    assert s16.count("HIBIT") == 1 and r"Plus editions & 6 & 5 & 4 & 2 & 1 & 1 & 50.0\% \\" in s16
    counts["at_least_2"]["n"] = 5
    (r / "recall" / "hibit.json").write_text(json.dumps({"coverage": {k: counts for k in ("full", "standard", "corrected")}}))
    with pytest.raises(ValueError):
        supplement.build_revision(r)


def _missed_group(n, records=True):
    g = {"profiles": n, "department": {"life_sciences_medicine": n - 1, "computational": 1, "bioengineering_related": 0, "other": 0},
         "score_on_yok_records": {"profiles_with_publication_list": n, "keyword_in_fields": 0, "below_200": n - 1,
                                  "below_200_at_most_one_article": 1, "share_below_10_pct_only": 0, "both_criteria_met": 1},
         "title_topics": {"profiles_with_a_work": 2, "sequencing_omics": 1, "structure_drug_design": 0, "machine_learning": 0,
                          "imaging_signals": 0, "none_of_these": 1}}
    if records:
        g["portal_records"] = {"pending_candidate": 1, "screened_no_match": 0, "no_record": n - 1}
    return g


def test_missed_table_counts_and_checks():
    data = {"groups": {"rsg": _missed_group(4), "hibit": _missed_group(3), "combined": _missed_group(6),
                       "catalogue": _missed_group(8, records=False)},
            "in_snapshot_not_catalogue": {"rsg": 2, "hibit": 1, "distinct": 3, "distinct_below_200": 2}}
    text = supplement.missed_table(data)
    assert "counts the one profile on both lists once" in text and r"Pending candidate & 1 (25.0) & 1 (33.3) & 1 (16.7) & --- \\" in text
    assert r"Below 200 points & 3 (75.0) & 2 (66.7) & 5 (83.3) & 7 (87.5) \\" in text and "2 of these 3 score below 200" in text
    data["groups"]["rsg"]["department"]["other"] = 1
    with pytest.raises(ValueError):
        supplement.missed_table(data)


def test_committed_tables_match_the_results(tmp_path):
    """Step 184: paper-bib/supp_tables.tex is the generator's output for the committed results, like numbers.tex."""
    repo = Path(__file__).resolve().parents[1]
    committed, folder = repo / "paper-bib" / "supp_tables.tex", repo / "results" / "2026-12-03"
    if not committed.exists() or not (folder / "summary.json").exists():
        pytest.skip("paper sources or results absent")
    supplement.main(["--results", str(folder), "--out", str(tmp_path / "t.tex")])
    assert (tmp_path / "t.tex").read_text(encoding="utf-8") == committed.read_text(encoding="utf-8")
