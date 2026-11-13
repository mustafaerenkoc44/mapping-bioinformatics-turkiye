"""Per-person indicators from the OpenAlex records of each member's bioinformatics works."""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .dataset import Data, bio_works, plausible_year
from .openalex import work_key


def work_countries(oa: Dict[str, Any]) -> set:
    codes = set()
    for auth in oa.get("authorships") or []:
        codes |= set(auth.get("countries") or [])
        for inst in auth.get("institutions") or []:
            if inst.get("country_code"):
                codes.add(inst["country_code"])
    return codes


def person_indicators(data: Data) -> pd.DataFrame:
    """One row per catalogue member: counts and shares over bio works found in OpenAlex."""
    oa_works = data.oa_works()
    rows = []
    for rec in data.catalogue:
        pairs = bio_works(rec, data.flags[rec["yok_id"]])
        found: List[Dict[str, Any]] = []
        for work, _ in pairs:
            oa = oa_works.get(work_key((work.get("ids") or {}).get("openalex")))
            if oa:
                found.append(oa)
        fwci = [w["fwci"] for w in found if isinstance(w.get("fwci"), (int, float))]
        intl = [len(work_countries(w) - {"TR"}) > 0 for w in found if work_countries(w)]
        top10 = [bool((w.get("citation_normalized_percentile") or {}).get("is_in_top_10_percent"))
                 for w in found if w.get("citation_normalized_percentile")]
        years = [plausible_year(w.get("year"), data.ref_year) for w, _ in pairs]
        years = [y for y in years if y]
        rows.append({
            "yok_id": rec["yok_id"],
            "bio_works": len(pairs),
            "bio_works_in_openalex": len(found),
            "international_share": float(np.mean(intl)) if intl else np.nan,
            "mean_fwci": float(np.mean(fwci)) if fwci else np.nan,
            "log_mean_fwci": math.log1p(float(np.mean(fwci))) if fwci else np.nan,
            "top10_share": float(np.mean(top10)) if top10 else np.nan,
            "oa_share": float(np.mean([bool((w.get("open_access") or {}).get("is_oa")) for w in found]))
            if found else np.nan,
            "citations": int(sum(int(w.get("cited_by_count") or 0) for w in found)),
            "first_bio_year": min(years) if years else np.nan,
            "career_years": (data.ref_year - min(years) + 1) if years else np.nan,
        })
    return pd.DataFrame(rows)
