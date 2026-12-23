import json
import re
from pathlib import Path

import pytest

from mbt import numbers


def test_get_and_fmt():
    s = {"a": {"b": [1, {"c": 0.2401}]}, "x": {"k:v": [3.0111, 1, 2, 0.06]}}
    assert numbers.get(s, "a/b[1]/c") == 0.2401
    assert numbers.get(s, "x/k:v[3]") == 0.06
    assert numbers.get({"t": {"Method / model": 5}}, "t/Method / model") == 5
    assert numbers.fmt(0.2401, "pp") == "24" and numbers.fmt(1571, ",d") == "1{,}571"
    assert numbers.fmt(3.0111, ".1f") == "3.0" and numbers.fmt("196a71a93", "short") == "196a71a"
    with pytest.raises(KeyError):
        numbers.get(s, "a/missing")


def test_every_macro_resolves_on_the_committed_results():
    # The papers' own results: the \SnapshotLabel of paper-bib/numbers.tex, not the newest folder. Step 95: a
    # newer label can be incomplete (2026-11-30 has no gender part and none of the repository-only files).
    repo = Path(__file__).resolve().parents[1]
    numbers_tex = repo / "paper-bib" / "numbers.tex"
    if not numbers_tex.exists():
        pytest.skip("paper sources absent")
    label = re.search(r"\\newcommand\{\\SnapshotLabel\}\{([^}]*)\}", numbers_tex.read_text(encoding="utf-8")).group(1)
    folder = repo / "results" / label
    if not (folder / "summary.json").exists():
        pytest.skip("no committed results")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key, rel in numbers.EXTRA_RESULTS:
        if (folder / rel).exists():
            summary[key] = json.loads((folder / rel).read_text(encoding="utf-8"))
    text = numbers.render(summary, folder)
    names_csv = [m[0] for m in numbers.CSV_MACROS] + [m[0] for m in numbers.DERIVED_MACROS]
    names = [m[0] for m in numbers.MACROS + numbers.OPTIONAL_MACROS
             + (numbers.REVISION_MACROS if "robustness" in summary else [])] \
        + [m[0] for m in numbers.conditional(summary) + numbers.panel(summary)]
    assert len(names) == len(set(names)) and all(n.isalpha() for n in names + names_csv)
    assert text.count(chr(92) + "newcommand") == len(names) + len(names_csv)
    assert len(set(names) | set(names_csv)) == len(names) + len(names_csv)
    assert "??" not in text


def test_number_macros_do_not_swallow_the_next_space():
    # Step 154: "\ToolsFirstYear and" printed "2005and"; a macro before a word needs {} (or ~).
    repo = Path(__file__).resolve().parents[1]
    sources = ["paper-bib/main.tex", "paper-bib/supplementary.tex", "submission/response_bib.tex",
               "paper-database/main.tex"]
    if not (repo / "paper-bib" / "numbers.tex").exists():
        pytest.skip("paper sources absent")
    sources = [f for f in sources if (repo / f).exists()]    # the public copy has no submission/ (Step 164)
    assert "paper-bib/main.tex" in sources
    names = set()
    for f in ("paper-bib/numbers.tex", "paper-database/numbers.tex"):
        names |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (repo / f).read_text(encoding="utf-8")))
    bad = [f"{f}: {m.group(0).split()[0]}" for f in sources
           for m in re.finditer(r"\\([A-Za-z]+)[ \t\n]+[A-Za-z0-9(]", (repo / f).read_text(encoding="utf-8"))
           if m.group(1) in names]
    assert not bad, bad


def test_uni_en_and_latex_text():
    assert numbers.uni_en("MARMARA \u00dcN\u0130VERS\u0130TES\u0130") == "Marmara University"
    assert numbers.uni_en("BO\u011eAZ\u0130\u00c7\u0130 \u00dcN\u0130VERS\u0130TES\u0130") == "Bo" + chr(92) + "u{g}azi" + chr(92) + "c{c}i University"
    assert numbers.uni_en("YILDIZ TEKN\u0130K \u00dcN\u0130VERS\u0130TES\u0130") == "Y" + chr(92) + "i{}ld" + chr(92) + "i{}z Technical University"
    assert numbers.uni_en("\u0130STANBUL \u00dcN\u0130VERS\u0130TES\u0130") == "Istanbul University"
    assert numbers.latex_text("A & B") == "A " + chr(92) + "& B"


def test_derived_values_on_small_tables(tmp_path):
    files = {
        "census/bio_output_by_year.csv": "year,article,proceedings\n2012,2,1\n2017,1,3\n2022,5,0\n",
        "topics/area_cooccurrence.csv": "area_a,area_b,members\nA & B,C,4\nD,E,9\n",
        "census/department_by_rank.csv": "dept_category,Professor,Associate professor,Assistant professor,Lecturer,Research assistant\n"
        + "".join(f'"{d}",1,1,1,0,1\n' for d in ("Molecular biology, genetics & biology", "Computer science & informatics",
                                                  "Bioengineering & biotechnology", "Medicine & pharmacy")),
        "training/phd_universities_tr.csv": "university,n\nANKARA \u00dcN\u0130VERS\u0130TES\u0130,2\nMARMARA \u00dcN\u0130VERS\u0130TES\u0130,5\nEGE \u00dcN\u0130VERS\u0130TES\u0130,1\n",
        "layers/project_funders.csv": "funder,projects,members\nUniversity (BAP),6,4\nTUBITAK,3,2\nInternational / EU,1,1\n"
                                      "TUSEB,2,2\n",
        "network/broker_profile.csv": "attribute,group,value,n,pct\nrank,brokers,Professor,8,80.0\nregion,others,TR1 Istanbul,3,30.0\n",
        "training/families.csv": "family_size,catalogue_members,generations,roots,universities,root_department\n3,2,2,1,2,X\n9,4,3,1,5,Y\n",
        "network/components.csv": "size,count\n1,4\n3,2\n20,1\n",
        "tools/tools_table.csv": "name,type,year,title,venue,doi,citations\nT1,Database,2010,t,Bioinformatics,d,4\nT2,Database,2018,t,BMC Bioinformatics,d,10\nT3,Database,2020,t,Bioinformatics,d,\n",
        "topics/rca_community_vs_turkiye.csv": "topic,name,works,share_pct,baseline_share_pct,rca,stable\nT1,Big,2,5.0,0.1,50.0,False\n"
                                                "T2,Net & Co,9,12.0,0.25,46.3,True\nT3,Mid,8,3.0,1.0,3.0,True\nT4,Low,6,1.0,2.0,0.5,True\n",
        "topics/rca_community_vs_world.csv": "topic,name,works,share_pct,baseline_share_pct,rca,stable\nT2,Net & Co,9,12.0,0.2,60.0,True\n",
        "universities/universities.csv": "university,members,city\nU A,6,\u0130stanbul\nU B,2,\u0130stanbul\nU C,5,Ankara\nU D,1,Van\n",
        "universities/university_edges.csv": "university_a,university_b,weight\nU A,U B,20\nU A,U C,1\nU B,U C,1\nU C,U D,1\n",
        "international/by_year.csv": "year,works,works_with_countries,international_pct,oa_pct\n2012,10,10,50.0,40.0\n2013,30,30,50.0,60.0\n2022,20,20,40.0,90.0\n",
        "topics/university_area_profiles.csv": "university,Multi-omics integration,Structural bioinformatics\nU1,50.0,10.0\nU2,0.0,20.0\nU3,30.0,30.0\n",
        "topics/emerging.csv": "year,works,Protein structure prediction,Structural biology\n2015,9,1,5\n2018,10,0,2\n2022,20,1,2\n",
        "impact/position_groups.csv": "degree_group,in_lcc,members,median_fwci,q1_fwci,q3_fwci,median_top10_pct\n"
        "0,0,40,1.2,0.4,2.0,0.0\n6+,1,30,1.6,0.8,2.5,16.0\n",
        "topics/culture_area_profiles.csv": "area,Computational,Hybrid,Life sciences & medicine\n"
        + "".join(f"{a},{i}0.0,{i}1.0,{i}2.0\n" for i, a in enumerate(
            ["Structural bioinformatics", "Cancer genomics / bioinformatics", "Comparative genomics",
             "Multi-omics integration"], start=1)) + "Labelled members,10,5,8\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    v = numbers.derived_values(tmp_path)
    assert (v["OutArticles"], v["OutProceedings"], v["OutArtEarly"], v["OutArtLate"], v["OutProcPeakYear"]) == (8, 4, 2, 5, 2017)
    assert round(v["OutProcShare"], 1) == 33.3
    assert (v["CoocFirstA"], v["CoocFirstN"], v["CoocSecondA"]) == ("D", 9, "A " + chr(92) + "& B")
    assert v["ProfShareCS"] == 25.0
    assert (v["PhdDomOne"], v["PhdDomOneN"], v["PhdDomThreeN"]) == ("Marmara University", 5, 1)
    assert (v["FundTotal"], v["FundIntl"], round(v["FundTuseb"], 1)) == (12, 100 / 12, 16.7)
    assert (v["FundTusebN"], v["FundTusebMembers"]) == (2, 2)
    assert (v["BrokerProfShare"], v["OthersProfShare"], v["OthersIstanbulShare"]) == (80.0, 0.0, 30.0)
    assert (v["LargestFamilyUnis"], v["SecondComponent"], v["SmallComponents"]) == (5, 3, 2)
    assert (v["ToolsFirstYear"], v["ToolsSinceTwentySixteen"], v["ToolsMedianCitations"]) == (2010, 2, 4)
    assert (v["ToolsVenueBioinformatics"], v["ToolsVenueBmc"], v["ToolsVenueNar"]) == (2, 1, 0)
    assert (v["UniProfiles"], v["UniLeadOmics"], v["UniLeadStructural"]) == (3, 2, 2)
    assert (round(v["OutProcShareMid"]), v["OutProcShareLate"]) == (75, 0.0)
    assert (v["RcaTopName"], v["RcaTopValue"]) == ("Net " + chr(92) + "& Co", 46.3)
    e = chr(92) + "emph"
    assert v["RcaHighList"] == e + "{Mid} and " + e + "{Low}"
    assert v["RcaLowList"] == e + "{Low}, " + e + "{Mid} and " + e + "{Net " + chr(92) + "& Co}"
    assert (v["RcaLowValue"], v["RcaWorldTopList"]) == (0.5, e + "{Net " + chr(92) + "& Co}")
    # Backbone: A-B (significant for A) and C-D (D has one tie); C is the best-connected large university.
    assert (v["UniLinked"], v["UniBackboneNodes"], v["UniBackboneCities"]) == (4, 4, 3)
    assert (v["UniBackboneIstanbul"], v["UniBackboneSameCity"], round(v["UniBackboneWeight"], 1)) == (1, 1, 91.3)
    assert (v["UniHubOne"], v["UniHubOneDeg"], v["UniHubTwo"]) == ("U C", "3", "U A")
    assert (v["OaShareEarly"], v["OaShareLate"]) == (55.0, 90.0)
    assert (v["StructPreWorks"], v["StructPostWorks"], v["StructPre"], v["StructPost"]) == (0, 1, 0.0, 5.0)
    assert (v["StructBroadPre"], v["StructBroadPost"]) == (20.0, 10.0)
    assert (v["PosIsolatedFwci"], v["PosIsolatedN"], v["PosHubFwci"], v["PosHubN"]) == (1.2, 40, 1.6, 30)
    assert (v["CultStructComp"], v["CultCompLife"], v["CultOmicsHybrid"]) == (10.0, 32.0, 41.0)


def test_revision_macros_are_unique_and_only_written_for_revision_summaries(monkeypatch):
    import pytest

    every = [m[0] for m in numbers.MACROS + numbers.OPTIONAL_MACROS + numbers.REVISION_MACROS + numbers.CONDITIONAL_MACROS]
    every += [m[0] for m in numbers.PANEL_MACROS]
    every += [m[0] for m in numbers.CSV_MACROS] + [m[0] for m in numbers.DERIVED_MACROS]
    assert len(every) == len(set(every)) and all(n.isalpha() for n in every)
    monkeypatch.setattr(numbers, "MACROS", [("SnapshotLabel", "provenance/label", "s")])
    monkeypatch.setattr(numbers, "OPTIONAL_MACROS", [])
    monkeypatch.setattr(numbers, "REVISION_MACROS", [("RobConfigs", "robustness/configurations", "d")])
    base = {"provenance": {"label": "t"}}
    assert "RobConfigs" not in numbers.render(base)
    assert chr(92) + "newcommand{" + chr(92) + "RobConfigs}{36}" in numbers.render(dict(base, robustness={"configurations": 36}))
    with pytest.raises(KeyError):
        numbers.render(dict(base, robustness={}))           # a revision summary must carry every value


def test_panel_macros_only_for_tasks_two_annotators_finished(monkeypatch):
    summary = {"panel": {
        "bio": {"annotators": 2, "items_all_labelled": 256, "mean_pairwise_kappa": 0.714,
                "mean_pairwise_ac1": 0.946, "catalogue_precision_pct": 91.4, "fleiss_kappa": None,
                "undecided": 13, "catalogue_precision_bounds_pct": {"split_as_no": 86.3, "split_as_yes": 91.4},
                "vs_llm_majority": {"items": 250, "agreement_pct": 93.6, "kappa": 0.55, "ac1": 0.9}},
        "identity": {"annotators": 1, "consensus_correct_pct": 100.0},
        "nonmatch": {"annotators": 2, "consensus_reason_pct": {"other": 4.04},
                     "models_vs_consensus": {"claude": {"agreement_pct": 88.6}}}}}
    assert dict(numbers.panel(summary)) == {
        "PanelBioAnnotators": "2", "PanelBioItems": "256", "PanelBioKappa": "0.71",
        "PanelBioGwet": "0.95", "PanelBioLlmGwet": "0.90",
        "PanelBioPrecision": "91", "PanelBioSplit": "13", "PanelBioPrecisionLow": "86",
        "PanelBioPrecisionHigh": "91", "PanelBioLlmItems": "250", "PanelBioLlmAgree": "94",
        "PanelBioLlmKappa": "0.55", "PanelNmAnnotators": "2", "PanelNmOther": "4", "PanelNmClaude": "89"}
    assert numbers.panel({}) == [] and numbers.panel({"panel": {"bio": {"annotators": 0}}}) == []
    monkeypatch.setattr(numbers, "MACROS", [("SnapshotLabel", "provenance/label", "s")])
    monkeypatch.setattr(numbers, "OPTIONAL_MACROS", [])
    text = numbers.render({"provenance": {"label": "t"}, **summary})
    assert "PanelBioKappa}{0.71}" in text and "PanelIdCorrect" not in text


def test_identity_sample_size_is_available_without_a_second_annotator():
    summary = {"panel": {"identity": {"items": 17, "annotators": 1, "consensus_correct_pct": 88,
                                      "consensus": {"correct": 15, "mixed": 2, "wrong": 0, "no_majority": 0}}}}
    got = dict(numbers.conditional(summary))
    assert got["AuditIdentityItems"] == "17"
    assert (got["AuditIdentityCorrect"], got["AuditIdentityMixed"], got["AuditIdentityWrong"]) == ("15", "2", "0")
    assert numbers.panel(summary) == []
    assert "AuditIdentityItems" not in dict(numbers.conditional({}))


def test_conditional_macros_only_when_the_value_exists():
    summary = {"validation": {"community": {"samples": 356, "pairwise_kappa": {"claude~grok": 0.7}}},
               "nonmatch": {"members": 30, "pairwise": {"claude~grok": {"agreement_pct": 91.04, "kappa": None}}}}
    got = dict(numbers.conditional(summary))
    assert got == {"ValSamples": "356", "NmMembers": "30", "NmPairCG": "91"}


def test_half_up_and_shares_recomputed_from_counts(tmp_path):
    # Step 167: a one-decimal share printed as a whole percent was rounded twice (48/88 = 54.55 -> 54.5 -> 54), and
    # Python's format rounds an exact half to even (32.5 -> 32 beside 37.5 -> 38).
    assert [numbers.half_up(x) for x in (32.5, 37.5, 54.545, 4.49, 0.5)] == ["33", "38", "55", "4", "1"]
    for rel, text in {
        "gender/by_rank.csv": "rank,female,male,female_pct\nProfessor,30,44,40.5\n",
        "census/rank.csv": "value,n,pct\nProfessor,183,71.5\nAssistant professor,73,28.5\n",
        "census/culture.csv": "value,n,pct\nComputational,111,43.4\nHybrid,50,19.5\nLife sciences & medicine,95,37.1\n",
        "topics/areas.csv": "area,members,pct_of_labelled\nMulti-omics integration,73,28.5\n",
        "topics/culture_area_profiles.csv": ("area,Computational,Hybrid,Life sciences & medicine\n"
                                             "Comparative genomics,4.5,2.0,9.5\n"),
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    summary = {"training": {"phd_abroad": 88, "phd_abroad_countries": {"US": 48}, "phd_abroad_us_share_pct": 54.5},
               "topics": {"labelled_members": 256}}
    exact = numbers.exact_shares(summary, tmp_path)
    shown = {k: numbers.half_up(v) for k, v in exact.items()}
    assert (shown["PhdUsShare"], shown["FemaleProfessor"], shown["RankAssistant"]) == ("55", "41", "29")
    assert (shown["AreaMultiOmics"], shown["CultCompComp"], shown["CultCompLife"]) == ("29", "5", "9")
    # Counts that do not reproduce the stored value are not used (the stored value stays).
    summary["training"]["phd_abroad_countries"]["US"] = 40
    assert "PhdUsShare" not in numbers.exact_shares(summary, None)


def test_rule_shares_and_figure_labels_round_once_from_counts():
    # Step 168: the rule's reasons over 844 works; 22.5 stood for 190/844 = 22.51% and printed 22.
    shares = {"type_not_covered": 45.9, "oa_other_author": 22.5, "title_mismatch_same": 15.5,
              "oa_author_missing": 10.4, "yok_record_error": 3.1, "national_not_in_oa": 2.6}
    summary = {"nonmatch": {"works": 844, "rule_reason_pct": dict(shares)}}
    shown = {k: numbers.half_up(v) for k, v in numbers.exact_shares(summary, None).items()}
    assert shown == {"NmRuleType": "46", "NmRuleOtherAuthor": "23", "NmRuleSame": "16", "NmRuleMissing": "10",
                     "NmRuleRecord": "3", "NmRuleNational": "3"}
    for works in (850, 900):    # 850: the counts do not add up; 900: they do, but 202/900 = 22.4 is not 22.5
        summary["nonmatch"]["works"] = works
        assert numbers.exact_shares(summary, None) == {}          # then every stored value stays
    summary["nonmatch"]["works"] = 844
    got = dict(numbers.conditional(summary, numbers.exact_shares(summary, None)))
    assert (got["NmRuleOtherAuthor"], got["NmRuleType"]) == ("23", "46")
    assert dict(numbers.conditional(summary))["NmRuleOtherAuthor"] == "22"      # without counts: format's rounding
    # Figure labels: 28.5% of 256 is 73/256 (29), 4.5% of 111 is 5/111 (5), 4.5% of 89 is 4/89 = 4.49 (4).
    assert [numbers.whole_pct(p, n) for p, n in ((28.5, 256), (4.5, 111), (4.5, 89), (37.5, 256), (19.5, 256))] \
        == ["29", "5", "4", "38", "20"]
    assert numbers.whole_pct(12.0, None) == "12" and numbers.whole_pct(22.5, 5000) == "23"


def test_the_database_snapshot_still_renders():
    # Step 167: revision-only macros were mandatory, so the Database paper's 2026-11-01 numbers no longer rendered.
    folder = Path(__file__).resolve().parents[1] / "results" / "2026-11-01"
    if not (folder / "summary.json").exists():
        pytest.skip("no committed 2026-11-01 results")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key, rel in numbers.EXTRA_RESULTS:
        if (folder / rel).exists():
            summary[key] = json.loads((folder / rel).read_text(encoding="utf-8"))
    assert "robustness" not in summary
    text = numbers.render(summary, folder)
    assert "\\newcommand{\\SensMembersRatioAll}" not in text and "\\newcommand{\\NMembers}" in text


def test_committed_numbers_match_the_results():
    # The committed macros are the generator's output for the committed results (no hand edits, no drift).
    repo = Path(__file__).resolve().parents[1]
    numbers_tex = repo / "paper-bib" / "numbers.tex"
    if not numbers_tex.exists():
        pytest.skip("paper sources absent")
    committed = numbers_tex.read_text(encoding="utf-8")
    label = re.search(r"\\newcommand\{\\SnapshotLabel\}\{([^}]*)\}", committed).group(1)
    folder = repo / "results" / label
    if not (folder / "summary.json").exists():
        pytest.skip("no committed results")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key, rel in numbers.EXTRA_RESULTS:
        if (folder / rel).exists():
            summary[key] = json.loads((folder / rel).read_text(encoding="utf-8"))
    assert numbers.render(summary, folder) == committed
