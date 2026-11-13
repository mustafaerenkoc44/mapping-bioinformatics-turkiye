"""Hand check of the YOK <-> OpenAlex identity matches (advisor's review, 2026-11-11).

The overlap share in ``mbt.identity`` is an identity signal, not an accuracy measure. Here a seeded
random sample of matched catalogue members is checked by hand: for each member the sheet shows the
YOK profile (name, university, department, ORCID) next to the matched OpenAlex author (link), the
overlap counts and a few titles from each side. The checker marks every match ``correct``,
``wrong`` or ``unsure``; ``score`` reports the precision with a Wilson 95% interval. An optional
``mixed_record`` column (``yes``) marks correct matches whose OpenAlex author record also holds works
of a different, same-name researcher; ``score`` counts them.

``sample`` writes the sheet with names to the private output folder on the analysis server (never
committed); ``score`` reads the filled decisions and writes counts only.

    python -m mbt.identity_check sample --snapshot S --derived D --out ~/trbio-papers/data/identity_check
    python -m mbt.identity_check score --decisions decisions.csv --out results/<label>/identity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .dataset import Data, load, plausible_year
from .identity import SCHOLARLY_TYPES, overlap

SEED = 20261111
N = 50
TITLES_PER_SIDE = 3
VERDICTS = ("correct", "wrong", "unsure")
Z95 = 1.959963984540054


def openalex_key(rec: Dict[str, Any]) -> str:
    ids = rec.get("ids") or {}
    key = str(ids.get("openalex_author_key") or ids.get("openalex_id") or "")
    return key.rsplit("/", 1)[-1]


def titles(rec: Dict[str, Any], source: str, ref_year: int, k: int = TITLES_PER_SIDE) -> List[str]:
    """The ``k`` most recent scholarly titles found on one side (``both``, ``yok`` or ``openalex``)."""
    rows = [(plausible_year(w.get("year"), ref_year) or 0, str(w.get("title") or "").strip())
            for w in rec.get("works") or []
            if w.get("source") == source and (w.get("type") or "") in SCHOLARLY_TYPES]
    rows = sorted((r for r in rows if r[1]), key=lambda r: (-r[0], r[1]))
    return [f"{y or '?'}: {t}" for y, t in rows[:k]]


def sample(data: Data, n: int = N, seed: int = SEED) -> List[Dict[str, Any]]:
    """Seeded simple random sample of the catalogue members that have a matched OpenAlex author."""
    matched = sorted((r for r in data.catalogue if openalex_key(r)), key=lambda r: str(r["yok_id"]))
    picked = random.Random(seed).sample(matched, min(n, len(matched)))
    rows = []
    for i, rec in enumerate(picked, 1):
        yok = (rec.get("affiliation") or {}).get("yok") or {}
        orcid = str((rec.get("ids") or {}).get("orcid") or "")
        o = overlap(rec)
        key = openalex_key(rec)
        rows.append({
            "sample_id": f"I{i:02d}",
            "yok_id": rec["yok_id"],
            "name": (rec.get("personal") or {}).get("full_name", ""),
            "university": yok.get("university", ""),
            "department": yok.get("department", ""),
            "match_method": (rec.get("match") or {}).get("method") or "",
            "orcid_url": f"https://orcid.org/{orcid}" if orcid else "",
            "openalex_url": f"https://openalex.org/{key}",
            "portal_url": f"https://trbio.info/researchers/{rec['yok_id']}",
            "works_both": o["both"], "works_yok_only": o["yok_only"], "works_openalex_only": o["openalex_only"],
            "overlap": None if math.isnan(o["overlap"]) else round(o["overlap"], 3),
            "titles_both": " | ".join(titles(rec, "both", data.ref_year)),
            "titles_yok_only": " | ".join(titles(rec, "yok", data.ref_year)),
            "titles_openalex_only": " | ".join(titles(rec, "openalex", data.ref_year)),
            "verdict": "", "note": "",
        })
    return rows


def wilson(k: int, n: int, z: float = Z95) -> Dict[str, float]:
    """Wilson score interval for ``k`` successes out of ``n``."""
    if n <= 0:
        raise ValueError("empty_sample")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"low": max(0.0, mid - half), "high": min(1.0, mid + half)}


def score(decisions: List[Dict[str, str]]) -> Dict[str, Any]:
    """Precision of the matches judged ``correct`` or ``wrong``; ``unsure`` ones are reported apart."""
    verdicts = [str(d.get("verdict") or "").strip().lower() for d in decisions]
    bad = sorted({v for v in verdicts if v not in VERDICTS})
    if bad:
        raise ValueError(f"unknown_verdicts: {bad}")
    k, wrong, unsure = verdicts.count("correct"), verdicts.count("wrong"), verdicts.count("unsure")
    judged = k + wrong
    ci = wilson(k, judged)
    mixed = sum(1 for d in decisions if str(d.get("mixed_record") or "").strip().lower() == "yes")
    return {"sampled": len(verdicts), "correct": k, "wrong": wrong, "unsure": unsure,
            "mixed_records": mixed, "mixed_records_pct": round(100.0 * mixed / len(verdicts), 1),
            "precision": round(k / judged, 3), "ci95_low": round(ci["low"], 3), "ci95_high": round(ci["high"], 3),
            "interval": "Wilson score, 95%", "seed": SEED,
            "population": "catalogue members with a matched OpenAlex author"}


FIELDS = ("sample_id", "yok_id", "name", "university", "department", "match_method", "orcid_url",
          "openalex_url", "portal_url", "works_both", "works_yok_only", "works_openalex_only", "overlap",
          "titles_both", "titles_yok_only", "titles_openalex_only", "verdict", "note")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    for name in ("--snapshot", "--derived", "--out"):
        s.add_argument(name, required=True, type=Path)
    s.add_argument("--n", type=int, default=N)
    c = sub.add_parser("score")
    c.add_argument("--decisions", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "sample":
        data = load(args.snapshot.expanduser(), args.derived.expanduser())
        out = args.out.expanduser() / data.label
        out.mkdir(parents=True, exist_ok=True)
        rows = sample(data, args.n)
        with (out / "identity_sample.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(json.dumps({"out": str(out), "rows": len(rows)}))
        return 0
    with args.decisions.open(encoding="utf-8-sig", newline="") as fh:
        result = score(list(csv.DictReader(fh)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hand_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
