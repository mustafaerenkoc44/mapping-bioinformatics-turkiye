"""Fetch OpenAlex work records (authorships, topics, open access, citations) for snapshot works.

Only the works trbio.info lists for a researcher are used (the portal's curated ``works``
list, after its de-duplication and misattribution fixes). Their OpenAlex ids are fetched in
batches of ``BATCH`` with an ``ids.openalex`` OR-filter, which costs one API credit per
batch and needs no key (the keyless allowance is about 1,000 requests a day). Responses are
cached per batch under ``data/openalex/works/<snapshot>/`` so a re-run only fetches what is
missing.

Usage (on the server):
    python -m mbt.openalex --snapshot data/snapshots/2026-11-01 --cache data/openalex
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .snapshot import load_snapshot

API = "https://api.openalex.org/works"
API_INSTITUTIONS = "https://api.openalex.org/institutions"
INSTITUTION_FIELDS = "id,display_name,ror,country_code,type,geo"
BATCH = 50
FIELDS = ("id,doi,title,publication_year,type,authorships,primary_location,open_access,"
          "cited_by_count,fwci,citation_normalized_percentile,primary_topic,topics,is_retracted,language")


def work_key(value: Any) -> str:
    """'https://openalex.org/W123' or 'W123' -> 'W123'; anything else -> ''."""
    key = str(value or "").strip().rstrip("/").rsplit("/", 1)[-1]
    return key if key[:1] == "W" and key[1:].isdigit() else ""


def snapshot_work_ids(records: Iterable[Dict[str, Any]], include_all: bool) -> List[str]:
    keys = set()
    for rec in records:
        if not (include_all or rec.get("in_catalog")):
            continue
        for work in rec.get("works") or []:
            key = work_key(((work or {}).get("ids") or {}).get("openalex"))
            if key:
                keys.add(key)
    return sorted(keys, key=lambda k: int(k[1:]))


def batches(keys: List[str], size: int = BATCH) -> List[List[str]]:
    return [keys[i:i + size] for i in range(0, len(keys), size)]


def batch_name(keys: List[str]) -> str:
    return hashlib.sha256(",".join(keys).encode()).hexdigest()[:16]


def fetch_batch(keys: List[str], get: Callable[..., Any], retries: int = 5, api: str = API,
                fields: str = FIELDS, id_filter: str = "ids.openalex") -> List[Dict[str, Any]]:
    params = {"filter": f"{id_filter}:" + "|".join(keys), "per_page": 200, "select": fields}
    for attempt in range(retries):
        resp = get(api, params=params, timeout=60)
        if resp.status_code == 200:
            return resp.json().get("results") or []
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        raise RuntimeError(f"openalex_http_{resp.status_code}")
    raise RuntimeError("openalex_retries_exhausted")


def write_cache(path: Path, keys: List[str], works: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {"requested": keys, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "works": works}
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    tmp.replace(path)


def read_cache(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def load_works(cache_dir: Path, key_fn: Callable[[Any], str] = None) -> Dict[str, Dict[str, Any]]:
    """All cached records of one snapshot, keyed by 'W..' (or, with key_fn, 'I..') id."""
    key_fn = key_fn or work_key
    out: Dict[str, Dict[str, Any]] = {}
    if not cache_dir or not Path(cache_dir).exists():
        return out
    for path in sorted(Path(cache_dir).glob("*.json.gz")):
        for work in read_cache(path)["works"]:
            key = key_fn(work.get("id"))
            if key:
                out[key] = work
    return out


def institution_key(value: Any) -> str:
    key = str(value or "").strip().rstrip("/").rsplit("/", 1)[-1]
    return key if key[:1] == "I" and key[1:].isdigit() else ""


def turkish_institution_ids(works: Dict[str, Dict[str, Any]], records: Iterable[Dict[str, Any]]) -> List[str]:
    """Turkish institutions in the works' authorships and the researchers' OpenAlex affiliations."""
    keys = set()
    for work in works.values():
        for auth in work.get("authorships") or []:
            for inst in auth.get("institutions") or []:
                if inst.get("country_code") == "TR":
                    keys.add(institution_key(inst.get("id")))
    for rec in records:
        for inst in (((rec.get("affiliation") or {}).get("openalex") or {}).get("institutions") or []):
            if inst.get("country_code") == "TR":
                keys.add(institution_key(inst.get("id")))
    keys.discard("")
    return sorted(keys, key=lambda k: int(k[1:]))


def fetch_all(keys: List[str], cache_dir: Path, get: Callable[..., Any], pause: float = 0.15,
              log: Callable[[str], None] = print, **batch_kw: Any) -> Dict[str, int]:
    fetched = cached = 0
    groups = batches(keys)
    for i, group in enumerate(groups, 1):
        path = cache_dir / f"{batch_name(group)}.json.gz"
        if path.exists():
            cached += 1
            continue
        write_cache(path, group, fetch_batch(group, get, **batch_kw))
        fetched += 1
        time.sleep(pause)
        if i % 50 == 0:
            log(f"progress {i}/{len(groups)}")
    return {"works": len(keys), "batches": len(groups), "fetched": fetched, "cached": cached}


# Baselines for revealed comparative advantage: works per primary topic, world and Turkiye.
BASELINES = {
    "world": "publication_year:2000-2025",
    "turkiye": "publication_year:2000-2025,authorships.institutions.country_code:TR",
}


def fetch_group_counts(filter_str: str, get: Callable[..., Any], group_by: str = "primary_topic.id",
                       pause: float = 0.15, retries: int = 5) -> Dict[str, Dict[str, Any]]:
    """Groups of ONE group_by page: {key: {"name", "count"}}.

    Keyless access returns at most 200 groups and refuses paging, so callers split the
    query (one subfield at a time) and this function fails loudly if a page is full.
    """
    params = {"filter": filter_str, "group_by": group_by, "per_page": 200}
    for attempt in range(retries):
        resp = get(API, params=params, timeout=90)
        if resp.status_code == 200:
            break
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        raise RuntimeError(f"openalex_http_{resp.status_code}")
    else:
        raise RuntimeError("openalex_retries_exhausted")
    groups = resp.json().get("group_by") or []
    if len(groups) >= 200:
        raise RuntimeError("group_by_page_full")
    out: Dict[str, Dict[str, Any]] = {}
    for grp in groups:
        key = str(grp.get("key") or "").rstrip("/").rsplit("/", 1)[-1]
        if key:
            out[key] = {"name": grp.get("key_display_name"), "count": int(grp.get("count") or 0)}
    time.sleep(pause)
    return out


def fetch_topic_baseline(filter_str: str, subfields: List[str], get: Callable[..., Any]) -> Dict[str, Dict[str, Any]]:
    """Works per primary topic for the given OpenAlex subfields (one request per subfield)."""
    out: Dict[str, Dict[str, Any]] = {}
    for sf in subfields:
        out.update(fetch_group_counts(f"{filter_str},primary_topic.subfield.id:{sf}", get))
    return out


def bio_subfields(snap: Path, derived: Path, works: Dict[str, Dict[str, Any]]) -> List[str]:
    """OpenAlex subfields of the catalogue's bioinformatics works (primary topics)."""
    from .portal_bridge import load_flags

    flags = load_flags(derived)
    keys = set()
    for rec in load_snapshot(snap):
        if not rec.get("in_catalog"):
            continue
        for work, flag in zip(rec.get("works") or [], flags[rec["yok_id"]]):
            if flag["bio"] and not flag["excluded"] and flag["kind"] in ("article", "proceedings"):
                oa = works.get(work_key((work.get("ids") or {}).get("openalex")))
                sf = (((oa or {}).get("primary_topic") or {}).get("subfield") or {}).get("id")
                if sf:
                    keys.add(str(sf).rstrip("/").rsplit("/", 1)[-1])
    return sorted(keys, key=lambda k: int(k) if k.isdigit() else 0)


def main(argv: Optional[List[str]] = None) -> int:
    import requests

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--all", action="store_true", help="also fetch works of out-of-catalogue records")
    ap.add_argument("--derived", type=Path, default=None, help="data/derived/<label> (for topic baselines)")
    args = ap.parse_args(argv)

    snap = args.snapshot.expanduser()
    keys = snapshot_work_ids(load_snapshot(snap), args.all)
    session = requests.Session()
    session.headers["User-Agent"] = "mapping-bioinformatics-turkiye (research; trbio.info)"
    works_dir = args.cache.expanduser() / "works" / snap.name
    summary = fetch_all(keys, works_dir, session.get, log=lambda m: print(m, flush=True))
    found = load_works(works_dir)
    summary["returned"] = len(found)
    summary["missing"] = len(set(keys) - set(found))
    print(json.dumps(summary))
    inst_keys = turkish_institution_ids(found, load_snapshot(snap))
    inst_dir = args.cache.expanduser() / "institutions" / snap.name
    inst = fetch_all(inst_keys, inst_dir, session.get, log=lambda m: print(m, flush=True),
                     api=API_INSTITUTIONS, fields=INSTITUTION_FIELDS, id_filter="openalex")
    inst["returned"] = len(load_works(inst_dir, institution_key))
    print(json.dumps({"institutions": inst}))
    if not args.derived:
        return 0
    subfields = bio_subfields(snap, args.derived.expanduser(), found)
    base_dir = args.cache.expanduser() / "baselines" / snap.name
    base_dir.mkdir(parents=True, exist_ok=True)
    for name, filt in BASELINES.items():
        path = base_dir / f"topics_{name}.json"
        if not path.exists():
            counts = fetch_topic_baseline(filt, subfields, session.get)
            path.write_text(json.dumps({"filter": filt, "subfields": subfields, "fetched_at": datetime.now(
                timezone.utc).isoformat(timespec="seconds"), "groups": counts}), encoding="utf-8")
        print(json.dumps({"baseline": name, "topics": len(json.loads(path.read_text(encoding="utf-8"))["groups"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
