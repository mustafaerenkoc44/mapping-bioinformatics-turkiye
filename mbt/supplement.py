"""Supplementary tables S1-S11 (and S12-S17 of the BIB revision) of the landscape paper, generated from a results directory.

    python -m mbt.supplement --results results/<label> --out paper-bib/supp_tables.tex

Every table is built from the CSV files the analyses wrote; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from .numbers import TR_LATEX
from .topics import LIFT_MIN_WORKS

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
SHORT_TYPE = {"Method / model": "Method", "Software / pipeline": "Software",
              "Web server / service": "Web server", "Dataset / benchmark": "Dataset", "Database": "Database"}
RAW = "\x00"   # marks a cell that is already LaTeX (not escaped)
# Step 68: generated text carries no raw non-ASCII. The 8-bit T1 fonts have no slot for a dotted
# capital I or a typographic apostrophe, so under XeTeX they vanished; escapes work in every engine.
UNICODE_TEX = {**{k: v for k, v in TR_LATEX.items() if k != "&"},
               "\u2019": "'", "\u2018": "`", "\u201c": "``", "\u201d": "''",
               "\u2013": "--", "\u2014": "---", "\u00e9": "\\'e", "\u00e1": "\\'a",
               "\u00ed": "\\'i", "\u00f3": "\\'o", "\u00e8": "\\`e",
               "\u00e4": '\\"a', "\u00c4": '\\"A'}


def tex_unicode(text: str) -> str:
    """Non-ASCII letters, quotes and dashes as LaTeX escapes; everything else unchanged."""
    return "".join(UNICODE_TEX.get(ch, ch) for ch in text)


def esc(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    if text.startswith(RAW):
        return text[len(RAW):]
    return "".join(SPECIAL.get(ch) or UNICODE_TEX.get(ch, ch) for ch in text)


def _heading(value: str) -> str:
    """Render explicit line breaks in a column heading, leaving data cells alone."""
    lines = [rf"\textbf{{{part}}}" for part in esc(value).split("\n")]
    return lines[0] if len(lines) == 1 else r"\shortstack{" + r"\\".join(lines) + "}"


def table(label: str, caption: str, df: pd.DataFrame, spec: str, long: bool = False,
          colsep: Optional[str] = None, fit_width: bool = False) -> str:
    """A booktabs table. Only a single-page tabular can be scaled to the line width."""
    caption = tex_unicode(caption)
    head = " & ".join(_heading(c) for c in df.columns) + r" \\"
    rows = [" & ".join(esc(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    sep = [rf"\setlength{{\tabcolsep}}{{{colsep}}}"] if colsep else []
    if long:
        return "\n".join([
            r"{\footnotesize", *sep, rf"\begin{{longtable}}{{{spec}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\",
            r"\toprule", head, r"\midrule", r"\endfirsthead",
            r"\toprule", head, r"\midrule", r"\endhead",
            *rows, r"\bottomrule", r"\end{longtable}}", ""])
    resize = [r"\resizebox{\linewidth}{!}{%"] if fit_width else []
    return "\n".join([
        r"\begin{table}[H]", r"\centering\small", rf"\caption{{{caption}}}\label{{{label}}}", *sep, *resize,
        rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule",
        r"\end{tabular}" + ("}" if fit_width else ""), r"\end{table}", ""])


def rca(df: pd.DataFrame, n_top: int = 12, n_bottom: int = 8) -> pd.DataFrame:
    s = df[df["stable"]].sort_values("rca", ascending=False)
    out = pd.concat([s.head(n_top), s.tail(n_bottom)]).drop_duplicates("topic")
    out = out[["name", "works", "share_pct", "baseline_share_pct", "rca"]]
    out.columns = ["OpenAlex topic", "Works", "Share (%)", "Baseline share (%)", "RCA"]
    return out


def blank_repeats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Show a grouping value only on the first row of its group."""
    out = df.copy()
    out[col] = out[col].where(out[col] != out[col].shift(), "")
    return out


CORE = ("core bioinformatics topics: OpenAlex fields Biochemistry, Genetics and Molecular Biology, "
        "and Computer Science")
ATTRIBUTE = {"culture": "Department culture", "rank": "Rank"}
FUNDER = {"TUBITAK": "T\u00dcB\u0130TAK", "TUSEB": "T\u00dcSEB"}
GENDER_INDICATOR = {"degree": "Degree (co-authors in the catalogue)", "in_lcc": "In the largest component (share)",
                    "betweenness": "Betweenness centrality",
                    "international_share": "Share of internationally co-authored works",
                    "log_mean_fwci": RAW + "Log(1\\,+\\,mean FWCI)"}
# Column heads of Table S11; "|" breaks a head into two lines so that seven variants fit a portrait page.
VARIANT = {"baseline": "Catalogue", "min_score_250": "Score|$\\geq$ 250", "min_score_300": "Score|$\\geq$ 300",
           "min_score_400": "Score|$\\geq$ 400", "article_10pct_rule": "Article-|only rule",
           "ratio_10pct_all": "10\\% rule|for all", "lead_author": "Lead|author",
           "identity_overlap_50pct": "Overlap|$\\geq$ 50\\%"}
# (row label, column, format) of the sensitivity table, one column per variant.
SENSITIVITY_ROWS = [("Members", "members", "{:.0f}"), ("Universities", "universities", "{:.0f}"),
                    ("Gini coefficient across universities", "gini_universities", "{:.3f}"),
                    ("Members in the three largest cities (\\%)", "big_three_share_pct", "{:.1f}"),
                    ("Computational departments (\\%)", "computational_pct", "{:.1f}"),
                    ("Life-science and medical departments (\\%)", "life_science_pct", "{:.1f}"),
                    ("Isolates (\\%)", "isolates_pct", "{:.1f}"), ("Components", "components", "{:.0f}"),
                    ("Largest component (\\%)", "lcc_share_pct", "{:.1f}"),
                    ("Internationally co-authored works (\\%)", "international_works_pct", "{:.1f}")]


def stacked(head: str) -> str:
    """A column head on one line, or on two (split at "|") as a right-aligned inner tabular."""
    parts = head.split("|")
    return head if len(parts) == 1 else "\\begin{tabular}[b]{@{}r@{}}" + "\\\\".join(parts) + "\\end{tabular}"


def sensitivity_table(s: pd.DataFrame) -> pd.DataFrame:
    """Indicators as rows and community definitions as columns (fits a portrait page)."""
    rows = [[RAW + label] + [fmt.format(v) for v in s[col]] for label, col, fmt in SENSITIVITY_ROWS]
    return pd.DataFrame(rows, columns=["Indicator"] + [RAW + stacked(VARIANT.get(v, v)) for v in s["variant"]])


def build(res: Path) -> str:
    """Tables S1-S11, numbered in the order in which the review text first cites them."""
    parts: List[str] = []
    f = pd.read_csv(res / "layers" / "project_funders.csv")
    f["funder"] = f["funder"].map(lambda v: FUNDER.get(v, v))
    f.columns = ["Funder group", "Projects", "Members with such a project"]
    parts.append(table("tab:s1", "Projects listed by catalogue members, by funder group (YÖK project records). "
                       "T\u00dcSEB: Health Institutes of Türkiye; BAP: university research funds.", f, "lrr"))

    lift = pd.read_csv(res / "topics" / "area_topic_lift.csv")
    # The analysis writes the labels in no fixed order; sort them by name, topics by lift.
    lift = lift.sort_values(["area", "lift", "openalex_topic"], ascending=[True, False, True], kind="stable")
    lift = blank_repeats(lift, "area")
    lift.columns = ["Sub-field (LLM label)", "OpenAlex topic", "Works", "Lift"]
    parts.append(table("tab:s2", "Face validity of the LLM sub-field labels: for each label, the OpenAlex primary "
                       "topics most over-represented among the bioinformatics works of the members who carry it "
                       f"(at most five topics, each with at least {LIFT_MIN_WORKS} works; labels without such a topic are not "
                       "shown). Lift: the topic's share of these "
                       "members' works divided by its share of all members' works.", lift,
                       ">{\\raggedright\\arraybackslash}p{4.4cm}>{\\raggedright\\arraybackslash}p{7.6cm}rr",
                       long=True))

    b = pd.read_csv(res / "network" / "broker_profile.csv")
    b = b[b["attribute"].isin(["culture", "rank"])]
    piv = b.pivot_table(index=["attribute", "value"], columns="group", values="pct", fill_value=0).reset_index()
    piv = piv[["attribute", "value", "brokers", "others"]]
    piv["attribute"] = blank_repeats(piv.assign(attribute=piv["attribute"].map(lambda a: ATTRIBUTE.get(a, a))),
                                     "attribute")["attribute"]
    piv.columns = ["Attribute", "Group", "Brokers (%)", "Other connected members (%)"]
    parts.append(table("tab:s3", "Brokers (top 5\\% betweenness) compared with other connected members.", piv, "llrr"))

    rc = pd.read_csv(res / "network" / "rich_club.csv")
    rc = rc[rc["k"] >= 1]
    rc.columns = [RAW + "Degree $k$", "Rich-club coefficient", "Randomised (mean)", "Normalised"]
    parts.append(table("tab:s4", "Rich-club coefficient of the co-publication network: density of ties among members "
                       "with degree above $k$, against the mean of 20 degree-preserving randomisations.", rc, "rrrr"))

    fam = pd.read_csv(res / "training" / "families.csv").sort_values("family_size", ascending=False).head(15)
    fam.columns = ["People", "Catalogue members", "Generations", "Roots", "Universities", "Root department"]
    parts.append(table("tab:s5", "The fifteen largest academic families (confirmed doctoral advisor--student links).",
                       fam, "rrrrrl", colsep="5.7pt"))

    a = pd.read_csv(res / "topics" / "areas.csv")
    a.columns = ["Sub-field (LLM label)", "Members", "% of labelled members"]
    parts.append(table("tab:s6", "Catalogue members per curated sub-field label.", a, "lrr"))

    for lab, name, cap in (("tab:s7", "rca_community_vs_turkiye",
                            "Revealed comparative advantage of the community against all works with a Turkish "
                            f"affiliation (2000--2025), within {CORE} (topics with $\\geq$ 5 community works; "
                            "highest and lowest)."),
                           ("tab:s8", "rca_community_vs_world",
                            f"Revealed comparative advantage of the community against all works worldwide (2000--2025), "
                            f"within {CORE} (topics with $\\geq$ 5 community works; highest and lowest).")):
        parts.append(table(lab, cap, rca(pd.read_csv(res / "topics" / f"{name}.csv")), "p{6.2cm}rrrr"))

    g = pd.read_csv(res / "gender" / "indicators.csv")
    g = g[["indicator", "female_mean", "male_mean", "female_median", "male_median", "mannwhitney_p"]].copy()
    g["indicator"] = g["indicator"].map(lambda i: GENDER_INDICATOR.get(i, i))
    for col in g.columns[1:]:
        g[col] = g[col].map(lambda x: f"{x:.3f}")
    g.columns = ["Indicator", "Women, mean", "Men, mean", "Women, median", "Men, median", "$p$"]
    g.columns = [g.columns[0]] + [RAW + c if c == "$p$" else c for c in g.columns[1:]]
    adjusted = (json.loads((res / "gender" / "gender.json").read_text(encoding="utf-8")).get("adjusted_models")
                if (res / "gender" / "gender.json").exists() else None)
    note = (" With the controls of the returnee comparison (rank, career length and department culture; least squares "
            "with robust standard errors), women's coefficient is $\\GenderFwciAdj$ (95\\% CI $\\GenderFwciAdjLow$ to "
            "$\\GenderFwciAdjHigh$, $p=\\GenderFwciAdjP$) for log(1\\,+\\,mean FWCI) and $\\GenderIntlAdj$ percentage "
            "points (95\\% CI $\\GenderIntlAdjLow$ to $\\GenderIntlAdjHigh$, $p=\\GenderIntlAdjP$) for the share of "
            "internationally co-authored works." if adjusted else "")
    parts.append(table("tab:s9", "Network position, international co-authorship and impact by gender (members with a "
                       "unanimous first-name label); $p$: Mann--Whitney test." + note, g,
                       ">{\\raggedright\\arraybackslash}p{4.6cm}rrrrr"))

    t = pd.read_csv(res / "tools" / "tools_table.csv")
    t = t[["name", "type", "year", "venue", "doi"]].copy()
    t["type"] = t["type"].map(lambda v: SHORT_TYPE.get(v, v))
    t["doi"] = t["doi"].map(lambda d: RAW + r"\url{" + str(d).replace("%", r"\%").replace("#", r"\#") + "}" if isinstance(d, str) and d else "")
    t.columns = ["Name", "Type", "Year", "Venue", "DOI"]
    parts.append(table("tab:s10", "Named tools and resources published by catalogue members with a Turkish affiliation on the paper.", t,
                       ">{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{1.6cm}r"
                       ">{\\raggedright\\arraybackslash}p{5.2cm}>{\\raggedright\\arraybackslash}p{4.7cm}", long=True))

    v = pd.read_csv(res / "sensitivity" / "variants.csv")
    s = sensitivity_table(v)
    ratio = ("; 10\\% rule for all: the 10\\% minimum share of bioinformatics publications applied to "
             "every member, also to those whose Y\\\"OK fields name bioinformatics"
             if "ratio_10pct_all" in set(v["variant"]) else "")
    lead = ("; Lead author: members who are first, last or sole author of at least one of their bioinformatics "
            "works in OpenAlex" if "lead_author" in set(v["variant"]) else "")
    overlap = ("; Overlap $\\geq$ 50\\%: the catalogue members whose Y\\\"OK and OpenAlex publication lists overlap "
               "by at least half" if "identity_overlap_50pct" in set(v["variant"]) else "")
    parts.append(table("tab:s11", "Headline findings under alternative definitions of the community. Catalogue: the "
                       "published catalogue (minimum score \\MinScore); Score $\\geq$ 250, 300, 400: stricter "
                       "minimum scores; Article-only rule: only articles count towards the 10\\% minimum share of "
                       "bioinformatics publications" + ratio + lead + overlap + ".", s,
                       ">{\\raggedright\\arraybackslash}p{3.2cm}" + "r" * (len(s.columns) - 1)))
    return "\n".join(parts)


# ----------------------------------------------------------------------------- BIB revision (S12-S17)
GRID_LABELS = {"source": {"yok": "YÖK", "openalex": "OpenAlex", "both": "Both"},
               "types": {"article": "Articles", "article+proceedings": "Articles + proc.", "bio": "Bioinformatics"},
               "window": {"all": "All years", "last10": "Last 10 years"},
               "large_teams": {"kept": "Kept", "dropped": "Dropped"}}
NETWORK_LABELS = {"copub": "Co-publication", "copub+project": "+ joint projects", "copub+funding": "+ shared awards",
                  "copub+advisor": "+ advisor--student", "copub+coadvisor": "+ advisor--co-advisor",
                  "extended": "Extended (all layers)"}
LABELLING = {"llm": "LLM areas (portal)", "native": "OpenAlex subfields", "mapped": "Areas via topic table"}
REASON = {"national_not_in_oa": "Journal article not found in OpenAlex",
          "oa_other_author": "In OpenAlex under another author record, same surname and initial",
          "oa_author_missing": "In OpenAlex without the member among the authors",
          "type_not_covered": "Conference contribution not found in OpenAlex",
          "yok_record_error": "Repeats another registry entry",
          "title_mismatch_same": "Same work under a differently worded title",
          "other": "Other"}
STRATUM = {"catalogue": "Catalogue members", "near_miss": "Highest-scoring non-members",
           "random_outside": "Random non-members"}


def _num(value, fmt: str = "{:.1f}") -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else fmt.format(value)


def build_revision(res: Path) -> str:
    """Tables S12-S17 of the revision (needs the robustness, multiplex, oa_areas, nonmatch, recall and validation parts)."""
    import json
    parts: List[str] = []
    g = pd.read_csv(res / "robustness" / "grid.csv")
    rows = []
    for r in g.itertuples(index=False):
        rows.append([GRID_LABELS["source"].get(r.source, r.source),
                     GRID_LABELS["types"].get(r.types, r.types), GRID_LABELS["window"].get(r.window, r.window),
                     GRID_LABELS["large_teams"].get(r.large_teams, r.large_teams) + (" (published)" if bool(r.default) else ""),
                     int(r.edges), _num(r.isolates_pct), _num(r.lcc_share_pct), _num(r.modularity, "{:.3f}"),
                     _num(r.small_world_sigma, "{:.2f}"), f"{r.same_university_obs_pct:.1f} / {r.same_university_exp_pct:.1f}"])
    # Heads of the wider columns on two lines, so that the table fits the page width.
    df = pd.DataFrame(rows, columns=["Source", "Publications", "Period", RAW + stacked("Teams|$>$ 20"), "Ties",
                                     RAW + stacked("Isolates|(\\%)"), RAW + stacked("Largest|(\\%)"), "Modularity",
                                     RAW + "$\\sigma$", RAW + stacked("Same univ.|(\\%)")])
    parts.append(table("tab:s12", "The co-publication network built in 36 ways: publication source, publication types, "
                       "period (all years or the last ten) and works with more than 20 authors kept or dropped. Largest: "
                       "share of members in the largest component; Same univ.: share of ties within a university, "
                       "observed / expected under degree-preserving random pairing. The published network is marked.",
                       df, "lll>{\\raggedright\\arraybackslash}p{1.6cm}rrrrrr", long=True, colsep="4pt"))

    m = pd.read_csv(res / "multiplex" / "measures.csv")
    m = m[m["network"].isin(NETWORK_LABELS)]
    df = pd.DataFrame([[NETWORK_LABELS[r.network], int(r.edges), _num(r.isolates_pct), _num(r.lcc_share_pct),
                        _num(r.clustering, "{:.3f}"), _num(r.modularity, "{:.3f}"), _num(r.small_world_sigma, "{:.2f}"),
                        f"{r.same_university_obs_pct:.1f} / {r.same_university_exp_pct:.1f}",
                        f"{r.same_culture_obs_pct:.1f} / {r.same_culture_exp_pct:.1f}"] for r in m.itertuples(index=False)],
                      columns=["Network", "Ties", "Isolates\n(%)", "Largest\n(%)", "Clustering", "Modularity",
                               RAW + "$\\sigma$", "Same univ.\n(%)", "Same culture\n(%)"])
    lay = pd.read_csv(res / "multiplex" / "layers.csv").set_index("layer")
    note = "; ".join(f"{NETWORK_LABELS.get('copub+' + k, k).lstrip('+ ')}: {int(lay.loc[k, 'edges'])} ties, "
                     f"{lay.loc[k, 'also_copub_pct']:.0f}\\% also co-publication ties"
                     for k in lay.index if k != "copub")
    fund_note = ""
    mx_summary = res / "multiplex" / "summary.json"
    if mx_summary.exists():
        f = json.loads(mx_summary.read_text(encoding="utf-8")).get("funding") or {}
        if f.get("available") and "max_award_outputs" in f:
            fund_note = (f" A shared OpenAlex funding award ties members only when it is specific: held by at most "
                         f"{f['max_award_members']} members, with at most {f['max_award_outputs']} funded works in "
                         f"OpenAlex and an identifier that is not a programme, scholarship or call code "
                         f"({f['awards_shared']} awards); keeping only the limit on members would give "
                         f"{f['edges_without_specificity_rule']} ties.")
    parts.append(table("tab:s13", "The extended collaboration network: the co-publication network with each added layer "
                       "and with all layers. Same univ., Same culture: observed / expected share of ties. Layers: "
                       + note + "." + fund_note, df, "lrrrrrrrr", colsep="4pt", fit_width=True))

    oa = json.loads((res / "oa_areas" / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for key in ("llm", "native", "mapped"):
        if key not in oa:
            continue
        o = oa[key]["coauthor_overlap"]
        rows.append([LABELLING[key], oa[key]["labelled_members"], _num(oa[key]["labels_per_member"], "{:.2f}"),
                     len(oa[key]["members_per_label"]), _num(o["mean_jaccard"], "{:.3f}"), _num(o["null_mean"], "{:.3f}"),
                     _num(o["p_value"], "{:.3f}")])
    df = pd.DataFrame(rows, columns=["Labelling", "Labelled\nmembers", "Labels\nper member", "Distinct\nlabels",
                                     "Co-publishers'\nJaccard", "Permutation\nnull", RAW + "$p$"])
    cmp_ = oa.get("mapped_vs_llm") or {}
    mp = oa.get("mapping") or {}
    parts.append(table("tab:s14", "Research areas with the portal's LLM labels and from OpenAlex topics. A member carries a label that holds at "
                       f"least {int(100 * oa['min_share'])}\\% of their bioinformatics works with an OpenAlex topic (at "
                       f"most {oa['max_labels']}; members with at least {oa['min_works']} such works). Topic table: "
                       f"{mp.get('topics', 0)} topics mapped by {len(mp.get('labellers', []))} labellers "
                       f"({', '.join(l.capitalize() for l in mp.get('labellers', []))}), {mp.get('topics_with_area', 0)} with "
                       "a majority area. Against the LLM areas, the mapped areas have precision "
                       f"{_num(cmp_.get('precision_vs_llm'), '{:.2f}')} and recall {_num(cmp_.get('recall_vs_llm'), '{:.2f}')}; "
                       f"{_num(cmp_.get('members_sharing_an_area_pct'), '{:.0f}')}\\% of the members labelled both ways "
                       "share an area.", df, "lrrrrrr", colsep="4pt", fit_width=True))

    nm = json.loads((res / "nonmatch" / "summary.json").read_text(encoding="utf-8"))
    names = nm.get("labellers", [])
    reasons = list(REASON)
    rows = [[REASON[c], _num((nm.get("rule_reason_pct") or {}).get(c, 0.0))]
            + [_num((nm.get("label_shares_pct") or {}).get(n, {}).get(c, 0.0)) for n in names] for c in reasons]
    df = pd.DataFrame(rows, columns=["Reason", "Rule (%)"] + [f"{n.capitalize()} (%)" for n in names])
    agree = ", ".join(f"{n.capitalize()} {v:.0f}\\%" for n, v in (nm.get("rule_vs_labeller_agreement_pct") or {}).items())
    works = nm["works"]
    pair = "; ".join(f"{' and '.join(x.capitalize() for x in k.split('~'))} agree on {v['agreement_pct']:.0f}\\%"
                     + (f" of the {v['items']} works both labelled" if v.get("items") and v["items"] < works else "")
                     + (f" ($\\kappa$ {v['kappa']:.2f})" if v.get("kappa") is not None else "")
                     for k, v in (nm.get("pairwise") or {}).items())
    partial = [f"{n.capitalize()} labelled {c} of the {works} works" for n, c in (nm.get("labelled") or {}).items()
               if c < works]
    partial_note = (" " + "; ".join(partial) + "; its shares and agreement refer to those works.") if partial else ""
    parts.append(table("tab:s15", f"Why YÖK-listed works lack a counterpart in the member's OpenAlex record: all "
                       f"{works} such works of {nm['members']} randomly drawn matched members, "
                       f"{_num(nm.get('found_in_openalex_pct'), '{:.0f}')}\\% found in OpenAlex by DOI or title. Rule: "
                       "reason assigned from the lookup evidence; labellers: LLMs given the same anonymous evidence. "
                       f"Agreement with the rule: {agree}. {pair}.{partial_note}", df,
                       ">{\\raggedright\\arraybackslash}p{6.4cm}" + "r" * (1 + len(names))))

    v = venue_coverage(res / "recall")
    rc = json.loads((res / "recall" / "recall_tr.json").read_text(encoding="utf-8"))
    cv, rsg = rc["core_venues"], rc["rsg"]
    if rsg["catalogue"] + rsg["recorded_not_catalogue"] + rsg["not_recorded"] != rsg["academics"]:
        raise ValueError("RSG counts do not sum to the linked population")
    hibit_file = res / "recall" / "hibit.json"
    national = hibit_file.exists()
    caption = (f"External reference sets and catalogue recall, {cv['years'][0]}--{cv['years'][1]}. "
               + ("In panel A, the" if national else "The") + " first two counts are works worldwide and works with a Turkish "
               "affiliation (TR). The remaining columns count YÖK academics linked via OpenAlex with at least "
               f"{cv['min_works']} TR works across sources. Academics may appear in several rows. "
               f"The catalogue includes {cv['all']['catalogue']} of {cv['all']['academics']} distinct academics "
               f"({cv['all']['recall_catalogue_pct']:.0f}\\%). "
               f"Of {rsg['people']} RSG-Turkey guide entries, {rsg['academics']} matched YÖK profiles. "
               f"Of these, {rsg['catalogue']} were in the catalogue ({rsg['recall_catalogue_pct']:.0f}\\%), "
               f"{rsg['recorded_not_catalogue']} were in the snapshot only, and {rsg['not_recorded']} had no snapshot match.")
    if national:
        if list(v.loc[v["Source"] == "HIBIT", "All\nworks"]) != [0]:
            raise ValueError("Recheck the HIBIT source before combining benchmarks")
        v = v.loc[v["Source"] != "HIBIT"]
        caption += (" The HIBIT source ID yielded no works before the country filter. Panel B uses national YÖK conference "
                    "records instead. Pairs are distinct normalised titles within a year. Each row broadens the rule above it. "
                    "Counts in the last four columns refer to profiles listing at least two pairs. The panels can overlap "
                    "and are not pooled.")
    block = table("tab:s16", caption, v, ">{\\raggedright\\arraybackslash}p{5.0cm}rrrrrr", colsep="4pt", fit_width=True)
    if national:
        coverage = json.loads(hibit_file.read_text(encoding="utf-8"))["coverage"]
        block = block.replace(r"\resizebox", r"\textbf{A. OpenAlex sources with indexed works}\par\smallskip"
                              + "\n" + r"\resizebox", 1)
        block = block.replace(r"\end{table}", hibit_panel(coverage) + "\n" + r"\end{table}")
    parts.append(block)

    sc = json.loads((res / "validation" / "scores.json").read_text(encoding="utf-8"))
    c = sc["community"]
    labellers = sorted(c.get("label_counts") or {})
    dis = c.get("disagreement") or {}
    by = (dis.get("split_by") or {}).get("stratum") or {}
    yes = dis.get("yes_share_by") or {}
    rows = []
    for k, label in STRATUM.items():
        if k not in by:
            continue
        rows.append([label, by[k]["samples"]] + [_num(((yes.get(n) or {}).get("stratum") or {}).get(k, {}).get("pct"), "{:.0f}")
                                                 for n in labellers] + [_num(by[k]["pct"], "{:.0f}")])
    for k in ("<10", "10-24", "25"):
        cell = ((dis.get("split_by") or {}).get("titles_shown") or {}).get(k)
        if cell:
            rows.append([f"Titles shown: {k.replace('-', '--')}", cell["samples"]]
                        + [_num(((yes.get(n) or {}).get("titles_shown") or {}).get(k, {}).get("pct"), "{:.0f}") for n in labellers]
                        + [_num(cell["pct"], "{:.0f}")])
    df = pd.DataFrame(rows, columns=["Dossiers", "Number"] + [f"{n.capitalize()}:\nyes (%)" for n in labellers]
                      + ["Not\nunanimous (%)"])
    kap = "; ".join(f"{' and '.join(x.capitalize() for x in k.split('~'))} {v_:.2f}" for k, v_ in (c.get("pairwise_kappa") or {}).items()
                    if v_ is not None)
    parts.append(table("tab:s17", "The model panel on the community question: share of dossiers each labeller judged "
                       "bioinformatics researchers and share of dossiers on which the labellers are not unanimous, by sample stratum "
                       f"and by the number of publication titles in the dossier. Cohen's $\\kappa$: {kap}.", df,
                       ">{\\raggedright\\arraybackslash}p{5.2cm}r" + "r" * (len(labellers) + 1),
                       colsep="4pt", fit_width=True))
    missed = res / "recall" / "missed.json"
    if missed.exists():
        parts.append(missed_table(json.loads(missed.read_text(encoding="utf-8"))))
    return "\n".join(parts)


def hibit_panel(coverage: dict) -> str:
    """Panel B of Table S16: HIBIT contributions in the national YOK records, one row per venue rule."""
    lines = [r"\par\medskip\textbf{B. HIBIT contributions in national Y\"OK records}\par\smallskip",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}", r"\toprule",
             r"\textbf{Venue rule} & \textbf{Pairs} & \textbf{Profiles} & $\geq 2$ & \textbf{In catalogue} & "
             r"\textbf{Snapshot only} & \textbf{Unmatched} & \textbf{Recall} \\", r"\midrule"]
    for key, title in (("full", "Full name"), ("standard", "Plus short forms"), ("corrected", "Plus editions")):
        counts, eligible = coverage[key], coverage[key]["at_least_2"]
        n = eligible["n"]
        if not n or sum(eligible[k] for k in ("catalog", "other", "absent")) != n:
            raise ValueError("Inconsistent HIBIT denominator")
        cells = [title, counts["title_years"], counts["at_least_1"]["n"], n, eligible["catalog"], eligible["other"],
                 eligible["absent"], f"{100 * eligible['catalog'] / n:.1f}\\%"]
        lines.append(" & ".join(map(str, cells)) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}"])


def missed_table(data: dict) -> str:
    """Table S18: people on the reference lists without a snapshot record, against the catalogue (counts only)."""
    order = ("rsg", "hibit", "combined", "catalogue")
    groups = [data["groups"][k] for k in order]

    def row(title: str, values: Sequence[Optional[int]], totals: Optional[Sequence[int]] = None) -> str:
        if totals is None:
            cells = [str(v) for v in values]
        else:
            cells = ["---" if v is None else f"{v} ({100 * v / n:.1f})" for v, n in zip(values, totals)]
        return " & ".join([title] + cells) + r" \\"

    def panel(letter: str, title: str, first: str, totals: Sequence[int], section: str, rows: Sequence[tuple]) -> List[str]:
        return ([r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{letter}. {title}}}}} \\", row(first, totals)]
                + [row(name, [g.get(section, {}).get(key) for g in groups], totals) for name, key in rows])

    n = [g["profiles"] for g in groups]
    lists = [g["score_on_yok_records"]["profiles_with_publication_list"] for g in groups]
    works = [g["title_topics"]["profiles_with_a_work"] for g in groups]
    for g in groups:
        records, score = g.get("portal_records"), g["score_on_yok_records"]
        if (sum(g["department"].values()) != g["profiles"] or (records and sum(records.values()) != g["profiles"])
                or score["below_200"] + score["share_below_10_pct_only"] + score["both_criteria_met"]
                != score["profiles_with_publication_list"]):
            raise ValueError("Inconsistent counts in S18")
    both = groups[0]["profiles"] + groups[1]["profiles"] - groups[2]["profiles"]
    words = {1: "one profile", 2: "two profiles", 3: "three profiles", 4: "four profiles"}
    lines = [r"\begin{table}[H]", r"\centering\small",
             r"\caption{Reference-list researchers with no snapshot record, compared with the catalogue members. Values are "
             r"numbers of Y\"OK profiles (\% of the profiles in the first row of each panel). The combined column counts the "
             + words.get(both, f"{both} profiles") + r" on both lists once.}\label{tab:s18}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
             r"& \textbf{RSG-Turkey} & \textbf{HIBIT} & \textbf{Combined} & \textbf{Catalogue} \\"]
    lines += panel("A", "Portal records by 3 December 2026", "Profiles", n, "portal_records",
                   (("Pending candidate", "pending_candidate"), ("Screened, no qualifying match", "screened_no_match"),
                    ("No screening record", "no_record")))
    lines += panel("B", "Department", "Profiles", n, "department",
                   (("Life sciences and medicine", "life_sciences_medicine"), ("Computational", "computational"),
                    ("Bioengineering and related", "bioengineering_related"), ("Other", "other")))
    lines += panel("C", r"Score on Y\"OK records alone", "Profiles with a publication list", lists, "score_on_yok_records",
                   ((r"Bioinformatics keyword among the Y\"OK fields", "keyword_in_fields"),
                    ("Below 200 points", "below_200"),
                    (r"\quad with at most one bioinformatics article", "below_200_at_most_one_article"),
                    (r"At least 200 points, share below 10\%", "share_below_10_pct_only"),
                    ("Both criteria met", "both_criteria_met")))
    lines += panel("D", "Topics in the titles of bioinformatics works", "Profiles with such a work", works, "title_topics",
                   (("Sequencing and omics", "sequencing_omics"), ("Structure and drug design", "structure_drug_design"),
                    ("Machine learning", "machine_learning"), ("Imaging or biomedical signals", "imaging_signals"),
                    ("None of these", "none_of_these")))
    rest = data["in_snapshot_not_catalogue"]
    lines += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize",
              "Topics can overlap. The table leaves out the researchers who are in the snapshot but not in the catalogue "
              f"({rest['rsg']} from RSG-Turkey and {rest['hibit']} from HIBIT, {rest['distinct']} distinct people); "
              f"{rest['distinct_below_200']} of these {rest['distinct']} score below 200 points in the portal.",
              r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def venue_coverage(folder: Path) -> pd.DataFrame:
    """Keep the TR benchmark fixed. Join the worldwide counts only as diagnostics."""
    tr = pd.read_csv(folder / "core_venues_tr.csv").set_index("venue", verify_integrity=True)
    world = pd.read_csv(folder / "core_venues_all.csv").set_index("venue", verify_integrity=True)
    if set(world.index) != set(tr.index):
        raise ValueError("Venue lists differ across retrievals")
    world = world.loc[tr.index]
    fields = ["catalogue", "recorded_not_catalogue", "not_recorded"]
    ta = tr["works_with_tr_affiliation"]
    counts = pd.concat([world["works"], ta, tr["strict_academics"], tr[fields]], axis=1)
    if (counts.isna().any().any() or (counts < 0).any().any() or (counts % 1 != 0).any().any()
            or not ta.equals(world["works_with_tr_affiliation"]) or not ta.equals(tr["works"])
            or (world["works"] < ta).any() or not tr[fields].sum(axis=1).equals(tr["strict_academics"])):
        raise ValueError("Inconsistent work or academic counts in S16")
    counts = counts.reset_index()
    counts.columns = ["Source", "All\nworks", "TR\nworks", "Eligible\nacademics", "In\ncatalogue",
                      "Snapshot\nonly", "No snapshot\nmatch"]
    return counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    text = build(args.results)
    if (args.results / "robustness" / "grid.csv").exists():      # the BIB revision's tables
        text += "\n" + build_revision(args.results)
    args.out.write_text("% Generated by mbt.supplement. Do not edit.\n" + text, encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
