import json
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
    root = Path(__file__).resolve().parents[1] / "results"
    summaries = sorted(root.glob("*/summary.json"))
    if not summaries:
        pytest.skip("no committed results")
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    for key, rel in numbers.EXTRA_RESULTS:
        if (summaries[-1].parent / rel).exists():
            summary[key] = json.loads((summaries[-1].parent / rel).read_text(encoding="utf-8"))
    text = numbers.render(summary, summaries[-1].parent)
    names_csv = [m[0] for m in numbers.CSV_MACROS] + [m[0] for m in numbers.DERIVED_MACROS]
    names = [m[0] for m in numbers.MACROS + numbers.OPTIONAL_MACROS]
    assert len(names) == len(set(names)) and all(n.isalpha() for n in names + names_csv)
    assert text.count(chr(92) + "newcommand") == len(names) + len(names_csv)
    assert len(set(names) | set(names_csv)) == len(names) + len(names_csv)
    assert "??" not in text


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
    assert (v["UniHubOne"], v["UniHubOneDeg"], v["UniHubTwo"]) == ("U C", 3, "U A")
    assert (v["OaShareEarly"], v["OaShareLate"]) == (55.0, 90.0)
    assert (v["StructPreWorks"], v["StructPostWorks"], v["StructPre"], v["StructPost"]) == (0, 1, 0.0, 5.0)
    assert (v["StructBroadPre"], v["StructBroadPost"]) == (20.0, 10.0)
    assert (v["PosIsolatedFwci"], v["PosIsolatedN"], v["PosHubFwci"], v["PosHubN"]) == (1.2, 40, 1.6, 30)
    assert (v["CultStructComp"], v["CultCompLife"], v["CultOmicsHybrid"]) == (10.0, 32.0, 41.0)
