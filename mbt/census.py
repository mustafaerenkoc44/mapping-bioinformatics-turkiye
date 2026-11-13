"""Section "The community at a glance": size, growth, geography, institutions, ranks, departments."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from . import classify, stats
from .dataset import Data, bio_works, plausible_year
from .institutions import fold

BIG_THREE = ("İstanbul", "Ankara", "İzmir")


def _share_table(series: pd.Series, order=None) -> pd.DataFrame:
    counts = series.value_counts()
    if order:
        counts = counts.reindex([o for o in order if o in counts.index] +
                                [i for i in counts.index if i not in order])
    out = counts.rename_axis("value").reset_index(name="n")
    out["pct"] = (100 * out["n"] / out["n"].sum()).round(1)
    return out


def uni_age_band(founded) -> str:
    if founded is None or pd.isna(founded):
        return "Unknown"
    founded = int(founded)
    if founded < 1982:
        return "Before 1982"
    if founded < 2006:
        return "1982-2005"
    return "2006 or later"


def unique_bio_works_by_year(data: Data) -> pd.DataFrame:
    """Distinct bioinformatics works of catalogue members per year (shared works counted once)."""
    seen = {}
    for rec in data.catalogue:
        for work, flag in bio_works(rec, data.flags[rec["yok_id"]]):
            year = plausible_year(work.get("year"), data.ref_year)
            if not year:
                continue
            oa = ((work.get("ids") or {}).get("openalex") or "").rsplit("/", 1)[-1]
            key = oa or f"{fold(work.get('title', ''))}|{year}"
            seen.setdefault(key, (year, flag["kind"]))
    df = pd.DataFrame(seen.values(), columns=["year", "kind"])
    return (df.groupby(["year", "kind"]).size().unstack(fill_value=0)
            .reindex(columns=["article", "proceedings"], fill_value=0).reset_index())


def run(data: Data, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    people = data.people()
    cat = people[people["in_catalog"]].copy()
    n = len(cat)

    _share_table(cat["rank"], classify.RANK_ORDER).to_csv(out / "rank.csv", index=False)
    dep = _share_table(cat["dept_category"], classify.DEPARTMENT_ORDER)
    dep["culture"] = dep["value"].map(classify.CULTURE)
    dep.to_csv(out / "department.csv", index=False)
    _share_table(cat["culture"]).to_csv(out / "culture.csv", index=False)
    pd.crosstab(cat["dept_category"], cat["rank"]).reindex(
        columns=[r for r in classify.RANK_ORDER if r in set(cat["rank"])]).to_csv(out / "department_by_rank.csv")
    _share_table(cat["region"].replace("", "Unmatched")).to_csv(out / "region.csv", index=False)
    _share_table(cat["city"].replace("", "Unmatched")).to_csv(out / "city.csv", index=False)
    _share_table(cat["uni_type"].replace("", "Unmatched")).to_csv(out / "university_type.csv", index=False)
    cat["uni_age"] = cat["uni_founded"].map(uni_age_band)
    _share_table(cat["uni_age"], ["Before 1982", "1982-2005", "2006 or later", "Unknown"]).to_csv(
        out / "university_age.csv", index=False)

    per_uni = cat.groupby("university").size().sort_values(ascending=False)
    per_uni.rename("n").rename_axis("university").reset_index().to_csv(out / "universities.csv", index=False)
    per_city = cat.groupby("city").size()
    pd.DataFrame(stats.lorenz(per_uni.values), columns=["unit_share", "people_share"]).to_csv(
        out / "lorenz_universities.csv", index=False)
    pd.DataFrame(stats.lorenz(per_city.values), columns=["unit_share", "people_share"]).to_csv(
        out / "lorenz_cities.csv", index=False)

    entry = cat["entry_year"].dropna().astype(int).value_counts().sort_index()
    years = range(int(entry.index.min()), data.ref_year + 1) if len(entry) else []
    growth = pd.DataFrame({"year": list(years)})
    growth["new_entrants"] = growth["year"].map(entry).fillna(0).astype(int)
    growth["cumulative"] = growth["new_entrants"].cumsum()
    growth.to_csv(out / "entry_years.csv", index=False)
    output = unique_bio_works_by_year(data)
    output.to_csv(out / "bio_output_by_year.csv", index=False)

    phd = cat["phd_in_turkiye"].map({True: "Türkiye", False: "Abroad"}).fillna("No doctorate listed")
    _share_table(phd).to_csv(out / "phd_origin.csv", index=False)

    def pct(mask) -> float:
        return round(100.0 * float(mask.sum()) / n, 1) if n else 0.0

    return {
        "n_catalogue": n,
        "n_records": len(people),
        "n_universities": int(per_uni.size),
        "n_cities": int(per_city.size),
        "gini_universities": round(stats.gini(per_uni.values), 3),
        "gini_cities": round(stats.gini(per_city.values), 3),
        "top10_universities_share_pct": round(100 * stats.top_share(per_uni.values, 10), 1),
        "big_three_cities_share_pct": pct(cat["city"].isin(BIG_THREE)),
        "istanbul_share_pct": pct(cat["city"] == "İstanbul"),
        "foundation_share_pct": pct(cat["uni_type"] == "foundation"),
        "post2006_universities_share_pct": pct(cat["uni_age"] == "2006 or later"),
        "unmatched_universities": int((~cat["uni_matched"]).sum()),
        "computational_share_pct": pct(cat["culture"] == "Computational"),
        "life_science_share_pct": pct(cat["culture"] == "Life sciences & medicine"),
        "hybrid_share_pct": pct(cat["culture"] == "Hybrid"),
        "median_entry_year": int(cat["entry_year"].dropna().median()) if cat["entry_year"].notna().any() else None,
        "entrants_since_2016_pct": pct(cat["entry_year"] >= 2016),
        "phd_abroad_pct": pct(cat["phd_in_turkiye"] == False),  # noqa: E712 -- None stays out
        "phd_listed_pct": pct(cat["phd_in_turkiye"].notna()),
        "unique_bio_works": int(output[["article", "proceedings"]].to_numpy().sum()),
        "holdings": holdings(data),
    }


DOCTORAL = ("DOKTORA", "BUTUNLESIK DOKTORA", "SANATTA YETERLIK")


def holdings(data: Data) -> Dict[str, int]:
    """Local records the catalogue holds beyond publications (counts over catalogue members)."""
    theses = [th for r in data.catalogue for th in r.get("supervised_theses") or []]
    projects = [p for r in data.catalogue for p in (r.get("yok_profile") or {}).get("projects") or []]
    patents = [p for r in data.catalogue for p in r.get("patents") or []]
    return {
        "supervised_theses": len(theses),
        "doctoral_theses": sum(1 for th in theses if fold(th.get("level", "")) in DOCTORAL),
        "members_with_theses": sum(1 for r in data.catalogue if r.get("supervised_theses")),
        "projects": len(projects),
        "members_with_projects": sum(1 for r in data.catalogue if (r.get("yok_profile") or {}).get("projects")),
        "patents": len(patents),
        "members_with_patents": sum(1 for r in data.catalogue if r.get("patents")),
    }
