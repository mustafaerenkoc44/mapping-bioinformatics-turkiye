"""Load one snapshot (+ derived work flags) and build the per-person analysis table."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from . import classify, institutions
from .portal_bridge import load_flags
from .snapshot import load_snapshot

MIN_YEAR = 1950
PHD_DEGREES = ("DOKTORA", "BUTUNLESIK DOKTORA")


@dataclass
class Data:
    label: str
    manifest: Dict[str, Any]
    flags_manifest: Dict[str, Any]
    records: List[Dict[str, Any]]                 # every exported record
    flags: Dict[str, List[Dict[str, Any]]]
    ref_year: int
    openalex_dir: Optional[Path] = None
    _people: Optional[pd.DataFrame] = field(default=None, repr=False)
    _oa: Optional[Dict[str, Dict[str, Any]]] = field(default=None, repr=False)

    @property
    def catalogue(self) -> List[Dict[str, Any]]:
        return [r for r in self.records if r.get("in_catalog")]

    def oa_works(self) -> Dict[str, Dict[str, Any]]:
        """OpenAlex records of the snapshot's works ({} when no cache was given)."""
        if self._oa is None:
            from .openalex import load_works
            self._oa = load_works(self.openalex_dir) if self.openalex_dir else {}
        return self._oa

    def people(self) -> pd.DataFrame:
        if self._people is None:
            self._people = people_table(self.records, self.flags, self.ref_year)
        return self._people


def load(snapshot_dir: Path, derived_dir: Path, openalex_dir: Optional[Path] = None) -> Data:
    snapshot_dir, derived_dir = Path(snapshot_dir), Path(derived_dir)
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    flags_manifest = json.loads((derived_dir / "work_flags.manifest.json").read_text(encoding="utf-8"))
    records = load_snapshot(snapshot_dir)
    flags = load_flags(derived_dir)
    if set(flags) != {r["yok_id"] for r in records}:
        raise ValueError("work_flags_do_not_match_snapshot")
    return Data(manifest.get("label", snapshot_dir.name), manifest, flags_manifest, records, flags,
                int(flags_manifest.get("ref_year") or 0), Path(openalex_dir) if openalex_dir else None)


def plausible_year(value: Any, ref_year: int) -> Optional[int]:
    try:
        year = int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None
    return year if MIN_YEAR <= year <= ref_year else None


def bio_works(rec: Dict[str, Any], flags: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(work, flag) pairs that trbio.info counts as bioinformatics articles or proceedings."""
    works = rec.get("works") or []
    if len(works) != len(flags):
        raise ValueError(f"flags_length_mismatch:{rec['yok_id']}")
    return [(w, f) for w, f in zip(works, flags)
            if f["bio"] and not f["excluded"] and f["kind"] in ("article", "proceedings")]


def phd_entry(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The (latest) doctorate in the YOK education history, if any."""
    entries = [e for e in (rec.get("yok_profile") or {}).get("education_history") or []
               if institutions.fold(e.get("degree", "")) in PHD_DEGREES]
    if not entries:
        return None
    def end_year(e):
        years = [int(y) for y in str(e.get("year_range") or "").replace(" ", "").split("-") if y.isdigit()]
        return max(years) if years else 0
    best = max(entries, key=end_year)
    uni = (best.get("university") or "").strip()
    ref = institutions.lookup(uni)
    return {"university": uni, "end_year": end_year(best) or None, "in_turkiye": ref is not None,
            "thesis_title": best.get("thesis_title") or ""}


def people_table(records: List[Dict[str, Any]], flags: Dict[str, List[Dict[str, Any]]],
                 ref_year: int) -> pd.DataFrame:
    rows = []
    for rec in records:
        yok = (rec.get("affiliation") or {}).get("yok") or {}
        uni = (yok.get("university") or "").strip()
        ref = institutions.lookup(uni) or {}
        bio = rec.get("bio") or {}
        prev = ((rec.get("_catalog_ineligibility") or {}).get("previous_computed_bio")) or {}
        score_src = bio if "total_score" in bio else prev
        years = sorted(y for y in (plausible_year(w.get("year"), ref_year)
                                   for w, _ in bio_works(rec, flags[rec["yok_id"]])) if y)
        phd = phd_entry(rec) or {}
        category = classify.department_category(yok.get("faculty", ""), yok.get("department", ""))
        rows.append({
            "yok_id": rec["yok_id"],
            "in_catalog": bool(rec.get("in_catalog")),
            "total_score": int(score_src.get("total_score") or 0),
            "last5_score": int(score_src.get("last5_score") or 0),
            "bio_ratio_pct": float(score_src.get("bio_ratio_pct") or 0.0),
            "rising_star": int(score_src.get("rising_star") or 0),
            "duayen": int(score_src.get("duayen") or 0),
            "rank": classify.rank((rec.get("personal") or {}).get("title", "")),
            "university": uni,
            "uni_matched": bool(ref),
            "city": ref.get("city", ""),
            "region": ref.get("region", ""),
            "uni_type": ref.get("type_en", ""),
            "uni_founded": int(ref["founded"]) if ref.get("founded") else None,
            "dept_category": category,
            "culture": classify.CULTURE[category],
            "n_bio_works": len(years),
            "entry_year": years[0] if years else None,
            "has_orcid": bool((rec.get("ids") or {}).get("orcid")),
            "has_openalex": bool((rec.get("ids") or {}).get("openalex_author_key")),
            "phd_university": phd.get("university"),
            "phd_end_year": phd.get("end_year"),
            "phd_in_turkiye": phd.get("in_turkiye"),
            "n_supervised_theses": len(rec.get("supervised_theses") or []),
            "n_projects": len((rec.get("yok_profile") or {}).get("projects") or []),
            "n_patents": len(rec.get("patents") or []),
        })
    return pd.DataFrame(rows)
