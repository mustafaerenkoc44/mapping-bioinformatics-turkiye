"""Read-only export of the trbio.info researcher records into a dated, private snapshot.

The snapshot is the single input of every analysis in this repository. It holds personal
data (names, YOK identifiers), so it stays on the analysis server under ``data/`` and is
never committed. Only aggregate results and a de-identified edge list are released.

Catalogue membership is taken from the portal's own ``public_catalog_filter`` so that the
papers describe exactly the people trbio.info lists on the snapshot date. All scored
records (in and out of the catalogue) are exported too, for the threshold sensitivity
analyses; ``in_catalog`` tells them apart.

Usage (on the server, with the portal's Python environment, read-only):
    python -m mbt.snapshot --portal-root ~/trbio-portal --out data/snapshots
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

FORMAT = "mbt_snapshot_v1"

# Never exported: contact details, photos, free-text biography, search helpers and
# internal bookkeeping of the portal.
DROP_TOP = {"search", "_profile_edit_revision", "_yok_cohort_publication",
            "_yok_engine_publication", "oa_held_wids", "updated_at"}
DROP_NESTED = {"personal": {"email", "image_url"}, "yok_profile": {"email"}, "bio": {"text"}}


def clean_record(doc: Dict[str, Any], in_catalog: bool,
                 coauthors: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Return a copy of one researcher record without contact or internal fields."""
    out: Dict[str, Any] = {}
    for key, value in doc.items():
        if key in DROP_TOP:
            continue
        if key in DROP_NESTED and isinstance(value, dict):
            value = {k: v for k, v in value.items() if k not in DROP_NESTED[key]}
        out[key] = value
    out["yok_id"] = str(doc["_id"])
    out.pop("_id", None)
    out["in_catalog"] = bool(in_catalog)
    out["coauthors_yok"] = [
        {"yok_id": str(c.get("yok_id") or ""), "count": int(c.get("count") or 0)}
        for c in (coauthors or []) if c.get("yok_id")
    ]
    return out


def _jsonl_gz(records: Iterable[Dict[str, Any]]) -> bytes:
    """Deterministic gzip (mtime 0, sorted keys) so identical data gives identical bytes."""
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for rec in records:
            gz.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
            gz.write(b"\n")
    return raw.getvalue()


def write_snapshot(records: List[Dict[str, Any]], out_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``researchers.jsonl.gz`` and ``manifest.json`` into a new directory."""
    out_dir.mkdir(parents=True, exist_ok=False)
    records = sorted(records, key=lambda r: r["yok_id"])
    blob = _jsonl_gz(records)
    (out_dir / "researchers.jsonl.gz").write_bytes(blob)
    manifest = dict(meta)
    manifest.update({
        "format": FORMAT,
        "records": len(records),
        "in_catalog": sum(1 for r in records if r["in_catalog"]),
        "researchers_sha256": hashlib.sha256(blob).hexdigest(),
    })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_snapshot(snap_dir: Path) -> List[Dict[str, Any]]:
    """Read a snapshot back and check it against its manifest."""
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    blob = (snap_dir / "researchers.jsonl.gz").read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest["researchers_sha256"]:
        raise ValueError("snapshot_checksum_mismatch")
    return [json.loads(line) for line in gzip.decompress(blob).decode("utf-8").splitlines() if line]


def _git_head(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 -- provenance only
        return ""


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--portal-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    args = ap.parse_args(argv)

    root = args.portal_root.expanduser().resolve()
    sys.path[:0] = [str(root), str(root / "scripts")]
    from portal.app.db import get_db  # noqa: E402 -- the portal is only importable here
    from portal.app.catalog_eligibility import public_catalog_filter
    from portal.app.candidate_visibility import publication_filter

    db = get_db()
    catalog = {str(d["_id"]) for d in db.researchers.find(public_catalog_filter(db), {"_id": 1})}
    docs = list(db.researchers.find(publication_filter({"bio": {"$exists": True}})))
    collabs = {str(c["_id"]): c.get("coauthors") or []
               for c in db.collabs.find({"_id": {"$in": [d["_id"] for d in docs]}})}
    records = [clean_record(d, str(d["_id"]) in catalog, collabs.get(str(d["_id"]))) for d in docs]
    missing = catalog - {r["yok_id"] for r in records}
    if missing:
        raise SystemExit(f"catalogue members missing from the export: {len(missing)}")

    config = db.scoring_config.find_one() or {}
    meta = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "portal_commit": _git_head(root),
        "scoring_config": {k: v for k, v in config.items() if k != "_id" and isinstance(v, (int, float, str, bool))},
        "catalogue_definition": "portal.app.catalog_eligibility.public_catalog_filter",
    }
    manifest = write_snapshot(records, args.out.expanduser() / args.label, meta)
    print(json.dumps({k: manifest[k] for k in ("label", "records", "in_catalog", "portal_commit")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
