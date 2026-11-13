"""Supplementary tables S1-S11 of the landscape paper, generated from a results directory.

    python -m mbt.supplement --results results/<label> --out paper-bib/supp_tables.tex

Every table is built from the CSV files the analyses wrote; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from .numbers import TR_LATEX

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


def table(label: str, caption: str, df: pd.DataFrame, spec: str, long: bool = False) -> str:
    caption = tex_unicode(caption)
    head = " & ".join(rf"\textbf{{{esc(c)}}}" for c in df.columns) + r" \\"
    rows = [" & ".join(esc(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    if long:
        return "\n".join([
            r"{\footnotesize", rf"\begin{{longtable}}{{{spec}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\",
            r"\toprule", head, r"\midrule", r"\endfirsthead",
            r"\toprule", head, r"\midrule", r"\endhead",
            *rows, r"\bottomrule", r"\end{longtable}}", ""])
    return "\n".join([
        r"\begin{table}[H]", r"\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule",
        r"\end{tabular}", r"\end{table}", ""])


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
                    "log_mean_fwci": "Log of mean FWCI"}
VARIANT = {"baseline": "Catalogue", "min_score_250": "Score $\\geq$ 250", "min_score_300": "Score $\\geq$ 300",
           "min_score_400": "Score $\\geq$ 400", "article_10pct_rule": "Article-only rule"}
# (row label, column, format) of the sensitivity table, one column per variant.
SENSITIVITY_ROWS = [("Members", "members", "{:.0f}"), ("Universities", "universities", "{:.0f}"),
                    ("Gini coefficient across universities", "gini_universities", "{:.3f}"),
                    ("Members in the three largest cities (\\%)", "big_three_share_pct", "{:.1f}"),
                    ("Computational departments (\\%)", "computational_pct", "{:.1f}"),
                    ("Life-science and medical departments (\\%)", "life_science_pct", "{:.1f}"),
                    ("Isolates (\\%)", "isolates_pct", "{:.1f}"), ("Components", "components", "{:.0f}"),
                    ("Largest component (\\%)", "lcc_share_pct", "{:.1f}"),
                    ("Internationally co-authored works (\\%)", "international_works_pct", "{:.1f}")]


def sensitivity_table(s: pd.DataFrame) -> pd.DataFrame:
    """Indicators as rows and community definitions as columns (fits a portrait page)."""
    rows = [[RAW + label] + [fmt.format(v) for v in s[col]] for label, col, fmt in SENSITIVITY_ROWS]
    return pd.DataFrame(rows, columns=["Indicator"] + [RAW + VARIANT.get(v, v) for v in s["variant"]])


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
                       "(at most five topics with at least three works each). Lift: the topic's share of these "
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
    parts.append(table("tab:s4", "Rich-club coefficient of the co-authorship network: density of ties among members "
                       "with degree above $k$, against the mean of 20 degree-preserving randomisations.", rc, "rrrr"))

    fam = pd.read_csv(res / "training" / "families.csv").sort_values("family_size", ascending=False).head(15)
    fam.columns = ["People", "Catalogue members", "Generations", "Roots", "Universities", "Root department"]
    parts.append(table("tab:s5", "The fifteen largest academic families (confirmed doctoral advisor--student links).", fam, "rrrrrl"))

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
    parts.append(table("tab:s9", "Network position, international co-authorship and impact by gender (members with a "
                       "unanimous first-name label); $p$: Mann--Whitney test.", g,
                       ">{\\raggedright\\arraybackslash}p{4.6cm}rrrrr"))

    t = pd.read_csv(res / "tools" / "tools_table.csv")
    t = t[["name", "type", "year", "venue", "doi"]].copy()
    t["type"] = t["type"].map(lambda v: SHORT_TYPE.get(v, v))
    t["doi"] = t["doi"].map(lambda d: RAW + r"\url{" + str(d).replace("%", r"\%").replace("#", r"\#") + "}" if isinstance(d, str) and d else "")
    t.columns = ["Name", "Type", "Year", "Venue", "DOI"]
    parts.append(table("tab:s10", "Named tools and resources published by catalogue members with a Turkish affiliation on the paper.", t,
                       ">{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{1.6cm}r"
                       ">{\\raggedright\\arraybackslash}p{5.2cm}>{\\raggedright\\arraybackslash}p{4.7cm}", long=True))

    s = sensitivity_table(pd.read_csv(res / "sensitivity" / "variants.csv"))
    parts.append(table("tab:s11", "Headline findings under alternative definitions of the community. Catalogue: the "
                       "published catalogue (minimum score \\MinScore); Score $\\geq$ 250, 300, 400: stricter "
                       "minimum scores; Article-only rule: only articles count towards the 10\\% minimum share of "
                       "bioinformatics publications.", s,
                       ">{\\raggedright\\arraybackslash}p{4.2cm}rrrrr"))
    return "\n".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    args.out.write_text("% Generated by mbt.supplement. Do not edit.\n" + build(args.results), encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
