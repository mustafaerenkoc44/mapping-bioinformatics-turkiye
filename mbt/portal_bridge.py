"""Per-work flags from the portal's own (methodology-locked) scoring code, plus a score check.

Run on the server with the portal's Python environment, after ``mbt.snapshot``. For every
work of every snapshot record it writes how trbio.info treats the work:

- ``kind``: ``article``, ``proceedings`` (including articles in conference-like venues),
  ``book`` or ``other``;
- ``excluded``: dropped by the Turkish-venue / Turkish-title rules;
- ``bio``: counts as a bioinformatics work (title, venue, YOK tag or journal override);
- ``quartile``: journal quartile used for scoring (articles only).

The rules mirror ``score_record`` in ``scripts/bioinformatics_ranking.py`` and call its
helpers, so they cannot drift silently: each record is also re-scored with the portal's
``score_one`` and the bio-article / bio-proceedings counts derived from the flags must match
it exactly. Nothing is written to the database.

Usage:
    python -m mbt.portal_bridge --portal-root ~/trbio-portal --snapshot data/snapshots/<label> \
        --out data/derived
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .snapshot import load_snapshot

FORMAT = "mbt_work_flags_v1"

# The scoring inputs that the portal's build_context reads under <root>/data (Step 93).
INPUT_FILES = ("scoring_config.json", "keyword_overrides.json", "journal_overrides.json",
               "scopus/scimagojr 2024.csv", "scopus/cwts_journal_indicators_2025.xlsx",
               "scopus/scopus_quartiles.json", "scopus/journal_quartile_overrides.json",
               "scopus/sjr_yearly.json")


def input_digests(inputs_root: Path) -> Dict[str, Optional[str]]:
    """sha256 of every scoring input under ``inputs_root/data``; None for an absent file."""
    out: Dict[str, Optional[str]] = {}
    for name in INPUT_FILES:
        path = inputs_root / "data" / name
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return out


def classify_work(w: Dict[str, Any], br: Any, kw: Any, j_inc: set, j_exc: set, jq: Any) -> Dict[str, Any]:
    """Mirror of the per-work branch of ``score_record`` (see module docstring)."""
    w_type = br.as_str(w.get("type"))
    if w_type in br.BOOK_TYPES:
        return {"kind": "book", "excluded": False, "bio": False, "quartile": None}
    if not w_type or (w_type not in br.ARTICLE_TYPES and w_type not in br.PROCEEDINGS_TYPES):
        return {"kind": "other", "excluded": False, "bio": False, "quartile": None}
    title, venue = br.as_str(w.get("title")), br.as_str(w.get("venue"))
    is_article = w_type in br.ARTICLE_TYPES
    kind = "proceedings" if (not is_article or (venue and br.is_conference_like_venue(venue))) else "article"
    if ((venue and br.is_excluded_turkish_venue_text(venue)) or (title and br.is_excluded_turkish_venue_text(title))
            or (title and br.is_excluded_turkish_bio_title(title))):
        return {"kind": kind, "excluded": True, "bio": False, "quartile": None}
    matches = set()
    if title:
        matches.update(br.match_keywords(title, kw))
    venue_norm = br.normalize_venue_name(venue) if venue else ""
    if venue and venue_norm not in j_exc:
        matches.update(br.match_keywords(venue, kw))
    if venue_norm and venue_norm in j_inc:
        matches.add("journal_override")
    for tag in br.as_list(w.get("yok_tags")):
        if isinstance(tag, str) and tag:
            matches.update(br.match_keywords(tag, kw))
    quartile = None
    if kind == "article" and jq is not None and jq.is_loaded:
        year_raw = br.safe_int(w.get("year"))
        year = int(year_raw) if isinstance(year_raw, int) and br.is_plausible_pub_year(int(year_raw)) else None
        issn = w.get("issn") if isinstance(w.get("issn"), list) else []
        quartile = jq.lookup(issn_list=issn, title=venue, year=year)
    return {"kind": kind, "excluded": False, "bio": bool(matches), "quartile": quartile}


def counts_from_flags(flags: List[Dict[str, Any]]) -> Dict[str, int]:
    bio_articles = sum(1 for f in flags if f["bio"] and f["kind"] == "article")
    bio_proc = sum(1 for f in flags if f["bio"] and f["kind"] == "proceedings")
    return {"bio_articles": bio_articles, "bio_proceedings": bio_proc}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--portal-root", required=True, type=Path)
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--inputs-root", type=Path, default=None,
                    help="folder whose data/ holds the scoring inputs, e.g. the exports written by "
                         "ops/server/portal_inputs.sh (default: --portal-root)")
    args = ap.parse_args(argv)

    root = args.portal_root.expanduser().resolve()
    inputs = args.inputs_root.expanduser().resolve() if args.inputs_root else root
    sys.path[:0] = [str(root), str(root / "scripts"), str(root / "portal" / "scripts")]
    import bioinformatics_ranking as br  # noqa: E402
    from portal.app.db import get_db  # noqa: E402
    import rescore_from_mongo as rescore  # noqa: E402

    snap = args.snapshot.expanduser()
    records = load_snapshot(snap)
    ctx = rescore.build_context(get_db(), inputs)
    rows, mismatches, checked, unscored = [], [], 0, 0
    for rec in records:
        flags = [classify_work(w or {}, br, ctx["kw"], ctx["j_inc"], ctx["j_exc"], ctx["jq"])
                 for w in rec.get("works") or []]
        scored = rescore.score_one(dict(rec, _id=rec["yok_id"]), ctx)
        rows.append({"yok_id": rec["yok_id"], "flags": flags, "scored": scored is not None})
        if scored is None:          # e.g. the 10% rule: no score, so it must be outside the catalogue
            unscored += 1
            if rec.get("in_catalog"):
                mismatches.append(rec["yok_id"])
            continue
        mine = counts_from_flags(flags)
        theirs = {"bio_articles": int(scored.get("bio_articles", 0)),
                  "bio_proceedings": int(scored.get("bio_publications", 0)) - int(scored.get("bio_articles", 0))}
        checked += 1
        if mine != theirs:
            mismatches.append(rec["yok_id"])
    if mismatches:
        raise SystemExit(f"flag/score mismatch for {len(mismatches)} of {checked} records")

    out_dir = args.out.expanduser() / snap.name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for row in sorted(rows, key=lambda r: r["yok_id"]):
            gz.write(json.dumps(row, sort_keys=True).encode() + b"\n")
    blob = raw.getvalue()
    (out_dir / "work_flags.jsonl.gz").write_bytes(blob)
    meta = {"format": FORMAT, "records": len(rows), "works": sum(len(r["flags"]) for r in rows),
            "ref_year": ctx.get("ref_year"), "last_years": ctx.get("last_years"),
            "score_check": f"{checked} records re-scored, 0 mismatches; {unscored} not scored (none in catalogue)",
            "work_flags_sha256": hashlib.sha256(blob).hexdigest(),
            "inputs_source": "exports" if args.inputs_root else "portal",
            "inputs_sha256": input_digests(inputs)}
    (out_dir / "work_flags.manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(meta))
    return 0


def load_flags(derived_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    meta = json.loads((derived_dir / "work_flags.manifest.json").read_text(encoding="utf-8"))
    blob = (derived_dir / "work_flags.jsonl.gz").read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta["work_flags_sha256"]:
        raise ValueError("work_flags_checksum_mismatch")
    rows = [json.loads(x) for x in gzip.decompress(blob).decode().splitlines() if x]
    return {r["yok_id"]: r["flags"] for r in rows}


if __name__ == "__main__":
    raise SystemExit(main())
