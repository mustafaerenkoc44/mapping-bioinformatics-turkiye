"""Recall of the community definition against two outside lists (BIB revision, editor's comment 1).

(1) Core venues. YOK academics with at least ``MIN_WORKS`` works published ``YEARS`` in twelve core
bioinformatics venues: Bioinformatics, Nucleic Acids Research, BMC Bioinformatics, Briefings in
Bioinformatics, PLoS Computational Biology, Database, NAR Genomics and Bioinformatics, IEEE/ACM TCBB,
RECOMB, ACM-BCB, HIBIT and ISMB. ISMB papers appear in Bioinformatics (its proceedings issue), so they
come with that journal. The primary-source filter does not capture all conference contributions; empty
sources stay visible in the counts (HIBIT has none in ``YEARS``, before any country filter). Two scopes: ``tr`` fetches the venues' works with at least one Turkish-affiliated
authorship (two requests); ``all`` fetches every work of these venues in those years (keyless, resumable: one
cache file per venue and year; about 240 requests, page-number paging). Authors are tied to YOK academics through the national
academic database of the companion project HocaPortal (read-only): its OpenAlex author links (asserted
by the source, not verified) and its YOK author ids, which are the ids trbio.info uses. A strict variant
also requires a Turkish affiliation on at least one of the academic's counted works. A second count also
ties the Turkish-affiliated authors without such a link (with ``MIN_WORKS`` works or more) by name: among the YOK academics their OpenAlex names name, exactly one must
work at one of their Turkish affiliations (a name alone is not enough: common names gave false links).
Names are used in memory on the server only and are never written.

(2) RSG-Turkiye guide (the ISCB Regional Student Group's list of bioinformatics researchers in Turkiye,
122 people on 2026-12-02). Each person is tied to a YOK academic through the OpenAlex author link or a
unique folded full name (with the university when a name is shared).

Each academic is then looked up in the snapshot by YOK profile id: in the catalogue; recorded by trbio.info
but not in the catalogue (below the minimum score or hidden); or not recorded. An absent record does not
say why it is absent: the first search of YOK Akademik covered every department, and the scored records are
a selection from it. People are only measured; nobody is added to the portal.

Three steps (on the server; the person-level files stay in ``data/``):
    python -m mbt.recall fetch  --cache data/openalex/venues --scope tr
    python -m mbt.recall export --cache data/openalex/venues --rsg data/recall/rsg.json \
        --out data/recall/<label>/hocaportal.json.gz          # reads HocaPortal's MongoDB, read-only
    python -m mbt.recall run    --snapshot data/snapshots/<label> --cache data/openalex/venues \
        --links data/recall/<label>/hocaportal.json.gz --out results/<label>/recall
Only counts and shares are written to ``results``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from .institutions import fold
from .snapshot import load_snapshot

API = "https://api.openalex.org/works"
AUTHORS_API = "https://api.openalex.org/authors"
NAME_FIELDS = "id,display_name,display_name_alternatives,affiliations"
NAME_BATCH = 50
VENUES = {
    "S52395412": "Bioinformatics (with ISMB proceedings)",
    "S134668137": "Nucleic Acids Research",
    "S19032547": "BMC Bioinformatics",
    "S91767247": "Briefings in Bioinformatics",
    "S86033158": "PLoS Computational Biology",
    "S4210201630": "Database",
    "S4210241000": "NAR Genomics and Bioinformatics",
    "S36029991": "IEEE/ACM Transactions on Computational Biology and Bioinformatics",
    "S4306420791": "RECOMB",
    "S7407087958": "ACM-BCB",
    "S7407089319": "HIBIT",
}
YEARS = (2016, 2025)
MIN_WORKS = 2
FIELDS = "id,publication_year,authorships"
SCOPES = ("tr", "all")
AUTHOR_RE = re.compile(r"A[0-9]{4,12}\Z")
HEX_RE = re.compile(r"[0-9a-f]{16}\Z")
STATUSES = ("catalogue", "recorded_not_catalogue", "not_recorded")


# ----------------------------------------------------------------------------- OpenAlex venues
def author_key(value: Any) -> str:
    key = str(value or "").strip().rstrip("/").rsplit("/", 1)[-1]
    return key if AUTHOR_RE.fullmatch(key) else ""


def minimal_work(work: Dict[str, Any], source: str) -> Optional[Dict[str, Any]]:
    """Only what recall needs: work id, year, venue, and per authorship the author id and whether that
    authorship carries a Turkish affiliation. Names and titles are not kept."""
    wid = str(work.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
    if not wid.startswith("W"):
        return None
    authors = []
    for auth in work.get("authorships") or []:
        key = author_key((auth.get("author") or {}).get("id"))
        if not key:
            continue
        codes = {(inst or {}).get("country_code") for inst in auth.get("institutions") or []}
        codes |= set(auth.get("countries") or [])
        authors.append({"a": key, "tr": "TR" in codes})
    return {"id": wid, "year": work.get("publication_year"), "venue": source, "authors": authors}


def _get_json(get: Callable[..., Any], params: Dict[str, Any], retries: int = 5, url: str = API) -> Dict[str, Any]:
    for attempt in range(retries):
        resp = get(url, params=params, timeout=90)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        raise RuntimeError(f"openalex_http_{resp.status_code}")
    raise RuntimeError("openalex_retries_exhausted")


def _source_of(work: Dict[str, Any]) -> str:
    sid = (((work.get("primary_location") or {}).get("source") or {}).get("id") or "")
    return str(sid).rstrip("/").rsplit("/", 1)[-1]


PER_PAGE = 200
MAX_PAGES = 50          # OpenAlex serves at most 10,000 results to page-number paging


def _fetch_all(filter_str: str, get: Callable[..., Any], source: Optional[str],
               pause: float = 0.2) -> List[Dict[str, Any]]:
    """Every work matching ``filter_str``, by page number (200 per page).

    Page-number paging needs no API key; cursor paging past the first page does (HTTP 401 since
    late 2026). Queries are kept below 10,000 results (one venue and year at most), else this fails.
    """
    params = {"filter": filter_str, "per_page": PER_PAGE,
              "select": FIELDS if source else FIELDS + ",primary_location"}
    out = []
    for page in range(1, MAX_PAGES + 1):
        body = _get_json(get, dict(params, page=page))
        results = body.get("results") or []
        out += [w for w in (minimal_work(r, source or _source_of(r)) for r in results) if w]
        count = int((body.get("meta") or {}).get("count") or 0)
        if count > MAX_PAGES * PER_PAGE:
            raise RuntimeError("query_over_10000_results")
        if len(results) < PER_PAGE or page * PER_PAGE >= count:
            return out
        time.sleep(pause)
    raise RuntimeError("query_over_10000_results")


def fetch_chunk(source: str, year: int, get: Callable[..., Any], pause: float = 0.2) -> List[Dict[str, Any]]:
    """Every work of one venue and year."""
    return _fetch_all(f"primary_location.source.id:{source},publication_year:{year}", get, source, pause)


def fetch_tr(get: Callable[..., Any], sources: Iterable[str] = VENUES, years: Tuple[int, int] = YEARS,
             pause: float = 0.2) -> List[Dict[str, Any]]:
    """The venues' works with at least one Turkish-affiliated authorship (one OR-filter)."""
    sources = list(sources)
    filter_str = ("primary_location.source.id:" + "|".join(sources)
                  + f",authorships.institutions.country_code:TR,publication_year:{years[0]}-{years[1]}")
    return [w for w in _fetch_all(filter_str, get, None, pause) if w["venue"] in set(sources)]


def tr_path(cache: Path, years: Tuple[int, int] = YEARS) -> Path:
    return cache / f"tr_{years[0]}-{years[1]}.json.gz"


def _write(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(dict(payload, fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds")), fh)
    tmp.replace(path)


def chunk_path(cache: Path, source: str, year: int) -> Path:
    return cache / f"{source}_{year}.json.gz"


def fetch_venues(cache: Path, get: Callable[..., Any], sources: Iterable[str] = VENUES,
                 years: Tuple[int, int] = YEARS, log: Callable[[str], None] = print,
                 scope: str = "all") -> Dict[str, Any]:
    """Fetch what is not cached yet; stop at the first failure (e.g. the keyless daily allowance) so a
    later run continues where this one stopped."""
    cache.mkdir(parents=True, exist_ok=True)
    if scope == "tr":
        if tr_path(cache, years).exists():
            return {"chunks_fetched_now": 0, "chunks_remaining": 0, "stopped_by": None}
        try:
            works = fetch_tr(get, sources, years)
        except RuntimeError as exc:
            return {"chunks_fetched_now": 0, "chunks_remaining": 1, "stopped_by": str(exc)}
        _write(tr_path(cache, years), {"scope": "tr", "years": list(years), "works": works})
        log(f"tr: {len(works)} works")
        return {"chunks_fetched_now": 1, "chunks_remaining": 0, "stopped_by": None}
    todo = [(s, y) for s in sources for y in range(years[0], years[1] + 1)
            if not chunk_path(cache, s, y).exists()]
    done, error = 0, None
    for source, year in todo:
        try:
            works = fetch_chunk(source, year, get)
        except RuntimeError as exc:
            error = str(exc)
            break
        _write(chunk_path(cache, source, year), {"source": source, "year": year, "works": works})
        done += 1
        log(f"{source} {year}: {len(works)} works")
    remaining = len(todo) - done
    return {"chunks_fetched_now": done, "chunks_remaining": remaining, "stopped_by": error}


def load_venue_works(cache: Path, sources: Iterable[str] = VENUES, years: Tuple[int, int] = YEARS,
                     scope: str = "all") -> Tuple[List[Dict[str, Any]], List[str]]:
    """(distinct works, missing cache file names)."""
    works, seen, missing = [], set(), []
    if scope == "tr":
        path = tr_path(cache, years)
        if not path.exists():
            return [], [path.name]
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)["works"], []
    for source in sources:
        for year in range(years[0], years[1] + 1):
            path = chunk_path(cache, source, year)
            if not path.exists():
                missing.append(path.name)
                continue
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for w in json.load(fh)["works"]:
                    if w["id"] not in seen:
                        seen.add(w["id"])
                        works.append(w)
    return works, missing


def venue_authors(works: List[Dict[str, Any]]) -> Set[str]:
    return {a["a"] for w in works for a in w["authors"]}


# ----------------------------------------------------------------------------- HocaPortal (read-only)
def rsg_rows(path: Path) -> List[Dict[str, Any]]:
    """The private RSG input: [{"status", "openalex", "names": [...], "university"}]."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_author_names(ids: Iterable[str], get: Callable[..., Any], pause: float = 0.2) -> Dict[str, Dict[str, List[str]]]:
    """OpenAlex author id -> {"names": display name and alternatives, "universities": Turkish affiliations}.
    Kept in memory only. An id that OpenAlex now serves under another (merged) id is left out."""
    ids = sorted(set(ids))
    out: Dict[str, Dict[str, List[str]]] = {}
    for i in range(0, len(ids), NAME_BATCH):
        part = ids[i:i + NAME_BATCH]
        body = _get_json(get, {"filter": "ids.openalex:" + "|".join(part), "per_page": NAME_BATCH,
                               "select": NAME_FIELDS}, url=AUTHORS_API)
        for r in body.get("results") or []:
            key = author_key(r.get("id"))
            if key not in part:
                continue
            names = [r.get("display_name")] + list(r.get("display_name_alternatives") or [])
            unis = [(a.get("institution") or {}).get("display_name") for a in r.get("affiliations") or []
                    if (a.get("institution") or {}).get("country_code") == "TR"]
            out[key] = {"names": [n for n in names if n], "universities": [u for u in unis if u]}
        time.sleep(pause)
    return out


# Folded Turkish university names -> the English form OpenAlex uses (word by word, plus the exceptions).
_UNI_WORDS = (("UNIVERSITESI", "UNIVERSITY"), ("TEKNIK", "TECHNICAL"))
_UNI_EXCEPTIONS = {
    "ORTA DOGU TEKNIK UNIVERSITESI": "MIDDLE EAST TECHNICAL UNIVERSITY",
    "IHSAN DOGRAMACI BILKENT UNIVERSITESI": "BILKENT UNIVERSITY",
    "IZMIR YUKSEK TEKNOLOJI ENSTITUSU": "IZMIR INSTITUTE OF TECHNOLOGY",
    "TOBB EKONOMI VE TEKNOLOJI UNIVERSITESI": "TOBB UNIVERSITY OF ECONOMICS AND TECHNOLOGY",
    "SAGLIK BILIMLERI UNIVERSITESI": "UNIVERSITY OF HEALTH SCIENCES",
}


def uni_key(name: str) -> str:
    """One comparable key for a Turkish (HocaPortal) or English (OpenAlex) university name."""
    key = fold(name)
    if key in _UNI_EXCEPTIONS:
        return _UNI_EXCEPTIONS[key]
    words = [dict(_UNI_WORDS).get(w, w) for w in key.split()]
    return " ".join(words)


def resolve_by_name(entry: Dict[str, List[str]], by_name: Dict[str, List[str]],
                    info: Dict[str, Dict[str, Any]]) -> Tuple[Optional[str], str]:
    """An OpenAlex author's names -> one YOK academic: among the academics any of the names names, exactly
    one whose university is one of the author's Turkish affiliations ("name_and_university"). A name that
    matches only academics elsewhere stays unlinked ("name_other_university"): on the 2026-12-03 venue
    authors a unique name alone tied Bioinformatics authors to, e.g., language-teaching staff."""
    names = {fold(n) for n in entry.get("names") or []} - {""}
    candidates = {h for n in names for h in by_name.get(n, [])}
    if not candidates:
        return None, "none"
    unis = {uni_key(u) for u in entry.get("universities") or []}
    same = {h for h in candidates if unis and uni_key(info.get(h, {}).get("university", "")) in unis}
    if len(same) == 1:
        return same.pop(), "name_and_university"
    return None, "ambiguous_name" if same else "name_other_university"


def export_hocaportal(db, authors: Set[str], rsg: List[Dict[str, Any]],
                      works: Optional[List[Dict[str, Any]]] = None,
                      fetch_names: Optional[Callable[[Set[str]], Dict[str, Dict[str, List[str]]]]] = None
                      ) -> Dict[str, Any]:
    """Read-only extract from HocaPortal: OpenAlex links of the venue authors, the RSG resolution, and
    field/title/status of the academics involved. Person-level; stays in ``data/``."""
    links: Dict[str, List[str]] = defaultdict(list)
    wanted = set(authors) | {r.get("openalex") for r in rsg if r.get("openalex")}
    for doc in db.identities.find({"entity_type": "academic", "authority": "openalex_author"},
                                  {"entity_id": 1, "value_normalized": 1}):
        key = str(doc.get("value_normalized") or "")
        if key in wanted and HEX_RE.fullmatch(str(doc.get("entity_id") or "")):
            links[key].append(doc["entity_id"])
    by_name: Dict[str, List[str]] = defaultdict(list)
    info: Dict[str, Dict[str, Any]] = {}
    # academics.primary_affiliation_id -> affiliations.institution_id -> institutions.name;
    # academics.primary_field_id -> field_scores (name = YOK science field, main = YOK basic field).
    institutions = {d["_id"]: fold(d.get("name") or "") for d in db.institutions.find({}, {"name": 1})}
    affiliation = {d["_id"]: d.get("institution_id") for d in db.affiliations.find({}, {"institution_id": 1})}
    fields = {d["_id"]: (str(d.get("name") or ""), str(d.get("main") or ""))
              for d in db.field_scores.find({}, {"name": 1, "main": 1})}
    for doc in db.academics.find({}, {"full_name": 1, "primary_affiliation_id": 1, "primary_field_id": 1,
                                      "title_raw": 1, "record_status": 1}):
        hid = str(doc["_id"])
        if not HEX_RE.fullmatch(hid):
            continue
        by_name[fold(doc.get("full_name") or "")].append(hid)
        field, main = fields.get(doc.get("primary_field_id"), ("", ""))
        info[hid] = {"university": institutions.get(affiliation.get(doc.get("primary_affiliation_id")), ""),
                     "field": field, "main_field": main,
                     "title": fold(doc.get("title_raw") or ""),
                     "published": doc.get("record_status") == "published"}
    resolved = [resolve_person(r, links, by_name, info) for r in rsg]
    name_links: Dict[str, str] = {}
    name_stats: Dict[str, Any] = {}
    name_error = ""
    if works is not None and fetch_names is not None:
        _, _, unlinked = venue_academics(works, {k: sorted(set(v)) for k, v in links.items()})
        try:
            entries = fetch_names(unlinked)
        except RuntimeError as exc:                 # e.g. OpenAlex refusing: the identity-only count stands
            entries, name_error = None, str(exc)
        if entries is not None:
            methods = Counter()
            for key in sorted(unlinked):
                if key not in entries:
                    methods["not_fetched"] += 1
                    continue
                hit, method = resolve_by_name(entries[key], by_name, info)
                methods[method] += 1
                if hit:
                    name_links[key] = hit
            name_stats = {"authors": len(unlinked), "methods": dict(methods)}
    keep = ({h for hs in links.values() for h in hs} | {r["academic"] for r in resolved if r["academic"]}
            | set(name_links.values()))
    return {"links": {k: sorted(set(v)) for k, v in links.items()},
            "name_links": name_links, "name_lookup": name_stats, "name_lookup_error": name_error,
            "academics": {h: info[h] for h in sorted(keep) if h in info},
            "rsg": resolved,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "academics_total": len(info), "identity_links_total": db.identities.estimated_document_count()}


def resolve_person(row: Dict[str, Any], links: Dict[str, List[str]], by_name: Dict[str, List[str]],
                   info: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """One RSG person -> a YOK academic id: the OpenAlex link if it names exactly one academic, else a
    folded full name that names exactly one academic, else the one among several of that name whose
    university matches. Anything else stays unresolved."""
    out = {"status": row.get("status"), "academic": None, "method": "none"}
    linked = sorted(set(links.get(row.get("openalex") or "", [])))
    if len(linked) == 1:
        out.update(academic=linked[0], method="openalex_link")
        return out
    uni = fold(row.get("university") or "")
    for name in row.get("names") or []:
        hits = sorted(set(by_name.get(fold(name), [])))
        if len(hits) == 1:
            out.update(academic=hits[0], method="unique_name")
            return out
        if len(hits) > 1 and uni:
            same = [h for h in hits if info.get(h, {}).get("university") == uni]
            if len(same) == 1:
                out.update(academic=same[0], method="name_and_university")
                return out
            out["method"] = "ambiguous_name"
    return out


# ----------------------------------------------------------------------------- analysis
def snapshot_status(records: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """YOK author id (lower-case hex, HocaPortal's key) -> catalogue / recorded_not_catalogue."""
    out = {}
    for rec in records:
        hid = str((rec.get("ids") or {}).get("yok_profile_id") or "").lower()
        if HEX_RE.fullmatch(hid):
            out[hid] = "catalogue" if rec.get("in_catalog") else "recorded_not_catalogue"
    return out


def snapshot_authors(records: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """The snapshot's own OpenAlex author id -> catalogue / recorded_not_catalogue (a diagnostic only:
    this link exists for recorded people alone, so it is never used to count recall)."""
    out = {}
    for rec in records:
        ids = rec.get("ids") or {}
        key = author_key(ids.get("openalex_author_key") or ids.get("openalex_id"))
        if key:
            out[key] = "catalogue" if rec.get("in_catalog") else "recorded_not_catalogue"
    return out


def snapshot_ids(records: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """YOK author id (lower-case hex) -> the snapshot's own OpenAlex author id, where it has one."""
    out = {}
    for rec in records:
        ids = rec.get("ids") or {}
        hid = str(ids.get("yok_profile_id") or "").lower()
        key = author_key(ids.get("openalex_author_key") or ids.get("openalex_id"))
        if HEX_RE.fullmatch(hid) and key:
            out[hid] = key
    return out


def link_check(works: List[Dict[str, Any]], links: Dict[str, List[str]], academics: Set[str],
               own: Dict[str, str], status: Dict[str, str]) -> Dict[str, int]:
    """HocaPortal's OpenAlex links (asserted by the source, not verified) against the snapshot's own OpenAlex
    id for the recorded academics among ``academics``. A different id is not always a wrong link: OpenAlex
    sometimes splits one person over several author ids."""
    pairs = {(a["a"], links[a["a"]][0]) for w in works for a in w["authors"] if len(links.get(a["a"], [])) == 1}
    out = Counter()
    for author, hid in pairs:
        if hid not in academics or status.get(hid) is None:
            continue
        if hid not in own:
            out["snapshot_without_openalex_id"] += 1
        else:
            out["same_openalex_id" if own[hid] == author else "other_openalex_id"] += 1
    return {k: out[k] for k in ("same_openalex_id", "other_openalex_id", "snapshot_without_openalex_id")}


def venue_academics(works: List[Dict[str, Any]], links: Dict[str, List[str]]
                    ) -> Tuple[Dict[str, Dict[str, Set[str]]], Dict[str, Any], Set[str]]:
    """(academic -> {"works", "tr_works", "venues"}, counts, unlinked Turkish-affiliated author ids with at
    least MIN_WORKS works); authors linked to several academics are left out."""
    per: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: {"works": set(), "tr_works": set(), "venues": set()})
    unlinked_tr: Dict[str, Set[str]] = defaultdict(set)
    ambiguous = set()
    for w in works:
        for a in w["authors"]:
            hits = links.get(a["a"], [])
            if len(hits) > 1:
                ambiguous.add(a["a"])
                continue
            if not hits:
                if a["tr"]:
                    unlinked_tr[a["a"]].add(w["id"])
                continue
            entry = per[hits[0]]
            entry["works"].add(w["id"])
            entry["venues"].add(w["venue"])
            if a["tr"]:
                entry["tr_works"].add(w["id"])
    unlinked = {a for a, s in unlinked_tr.items() if len(s) >= MIN_WORKS}
    stats = {"ambiguous_author_ids": len(ambiguous), "unlinked_tr_authors_min_works": len(unlinked)}
    return dict(per), stats, unlinked


def _classify(academics: Iterable[str], status: Dict[str, str]) -> Counter:
    return Counter(status.get(h, "not_recorded") for h in academics)


def _recall(counts: Counter) -> Dict[str, Any]:
    total = sum(counts[s] for s in STATUSES)
    return {"academics": total, **{s: counts[s] for s in STATUSES},
            "recall_catalogue_pct": round(100 * counts["catalogue"] / total, 1) if total else None,
            "recall_recorded_pct": round(100 * (counts["catalogue"] + counts["recorded_not_catalogue"]) / total, 1)
            if total else None}


def _groups(academics: Iterable[str], info: Dict[str, Dict[str, Any]], key: str, top: int = 12) -> Dict[str, int]:
    c = Counter((info.get(h, {}).get(key) or "unknown") for h in academics)
    return dict(c.most_common(top))


def analyse(works: List[Dict[str, Any]], missing_chunks: List[str], hp: Dict[str, Any],
            status: Dict[str, str], scope: str = "all",
            snap_authors: Optional[Dict[str, str]] = None,
            own_ids: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    links, info = hp["links"], hp["academics"]
    per, link_stats, unlinked = venue_academics(works, links)
    in_snapshot = Counter((snap_authors or {}).get(a, "not_in_snapshot") for a in unlinked)
    all_set = {h for h, e in per.items() if len(e["works"]) >= MIN_WORKS}
    strict = {h for h in all_set if per[h]["tr_works"]}
    counts_all, counts_strict = _classify(all_set, status), _classify(strict, status)
    missed = {h for h in strict if status.get(h, "not_recorded") == "not_recorded"}
    by_venue = []
    for source, name in VENUES.items():
        vw = [w for w in works if w["venue"] == source]
        tr = [w for w in vw if any(a["tr"] for a in w["authors"])]
        members = {h for h in strict if source in per[h]["venues"]}
        c = _classify(members, status)
        by_venue.append({"venue": name, "works": len(vw), "works_with_tr_affiliation": len(tr),
                         "strict_academics": len(members), **{s: c[s] for s in STATUSES}})
    venue = {
        "scope": scope, "years": list(YEARS), "min_works": MIN_WORKS, "venues": len(VENUES),
        "chunks_missing": len(missing_chunks), "works": len(works),
        "works_with_tr_affiliation": sum(1 for w in works if any(a["tr"] for a in w["authors"])),
        "linked_academics_any_work": len(per), **link_stats,
        # Unlinked authors that the snapshot's own OpenAlex ids place in trbio.info (not counted as recall)
        "unlinked_tr_authors_by_snapshot_openalex_id": {
            s: in_snapshot[s] for s in ("catalogue", "recorded_not_catalogue", "not_in_snapshot")},
        "all": _recall(counts_all), "strict_tr_affiliation": _recall(counts_strict),
        # Author-academic links of the recorded academics counted in "all", against the snapshot's own ids
        "identity_links_vs_snapshot": link_check(works, links, all_set, own_ids or {}, status),
        "not_recorded_by_main_field": _groups(missed, info, "main_field"),
        "not_recorded_by_field": _groups(missed, info, "field"),
        "not_recorded_by_title": _groups(missed, info, "title"),
    }
    if hp.get("name_lookup"):
        combined = dict(links)
        combined.update({k: [h] for k, h in (hp.get("name_links") or {}).items() if k not in links})
        per2, stats2, _ = venue_academics(works, combined)
        all2 = {h for h, e in per2.items() if len(e["works"]) >= MIN_WORKS}
        strict2 = {h for h in all2 if per2[h]["tr_works"]}
        missed2 = {h for h in strict2 if status.get(h, "not_recorded") == "not_recorded"}
        venue["with_name_links"] = {
            "name_lookup": hp["name_lookup"], "name_links": len(hp.get("name_links") or {}),
            "unlinked_tr_authors_min_works": stats2["unlinked_tr_authors_min_works"],
            "all": _recall(_classify(all2, status)), "strict_tr_affiliation": _recall(_classify(strict2, status)),
            "not_recorded_by_main_field": _groups(missed2, info, "main_field"),
            "not_recorded_by_field": _groups(missed2, info, "field"),
            "not_recorded_by_title": _groups(missed2, info, "title")}
    rsg = hp.get("rsg") or []
    resolved = [r for r in rsg if r["academic"]]
    rsg_status = Counter()
    for r in rsg:
        if r["academic"]:
            rsg_status[status.get(r["academic"], "not_recorded")] += 1
        elif r.get("status") in ("catalogue", "recorded_not_catalogue"):
            rsg_status[r["status"]] += 1           # in trbio.info, but HocaPortal did not resolve them
    rsg_missed = {r["academic"] for r in resolved if status.get(r["academic"], "not_recorded") == "not_recorded"}
    summary = {
        "core_venues": venue,
        "rsg": {"people": len(rsg), "resolved_to_yok_academic": len(resolved),
                "methods": dict(Counter(r["method"] for r in rsg)),
                "not_a_yok_academic_or_unresolved": len(rsg) - sum(rsg_status.values()),
                **_recall(rsg_status),
                "not_recorded_by_main_field": _groups(rsg_missed, info, "main_field"),
                "not_recorded_by_field": _groups(rsg_missed, info, "field"),
                "not_recorded_by_title": _groups(rsg_missed, info, "title")},
        "hocaportal": {"academics_total": hp.get("academics_total"),
                       "identity_links_total": hp.get("identity_links_total"),
                       "exported_at": hp.get("exported_at")},
    }
    return summary, by_venue


def run(snapshot: Path, cache: Path, links_path: Path, out: Path, scope: str = "all") -> Dict[str, Any]:
    import pandas as pd

    works, missing = load_venue_works(cache, scope=scope)
    with gzip.open(links_path, "rt", encoding="utf-8") as fh:
        hp = json.load(fh)
    records = list(load_snapshot(snapshot))
    summary, by_venue = analyse(works, missing, hp, snapshot_status(records), scope, snapshot_authors(records),
                                snapshot_ids(records))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(by_venue).to_csv(out / f"core_venues_{scope}.csv", index=False)
    (out / f"recall_{scope}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _session():
    """HTTP session for OpenAlex. With ``OPENALEX_API_KEY`` in the environment (set by ops/server/recall.sh
    only when the owner asks for it) the key goes in the Authorization header, never in a URL or a log."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "mapping-bioinformatics-turkiye (research; trbio.info)"
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if key:
        session.headers["Authorization"] = "Bearer " + key
    return session


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--cache", required=True, type=Path)
    f.add_argument("--scope", choices=SCOPES, default="all")
    e = sub.add_parser("export")
    e.add_argument("--cache", required=True, type=Path)
    e.add_argument("--scope", choices=SCOPES, default="all")
    e.add_argument("--rsg", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--mongo", default="mongodb://127.0.0.1:27017")
    e.add_argument("--db", default="hocaportal")
    e.add_argument("--no-names", action="store_true", help="skip the name lookup of unlinked authors")
    r = sub.add_parser("run")
    r.add_argument("--snapshot", required=True, type=Path)
    r.add_argument("--cache", required=True, type=Path)
    r.add_argument("--links", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--scope", choices=SCOPES, default="all")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        session = _session()
        print(json.dumps(fetch_venues(args.cache.expanduser(), session.get, log=lambda m: print(m, flush=True),
                                      scope=args.scope)))
        return 0
    if args.cmd == "export":
        from pymongo import MongoClient

        works, missing = load_venue_works(args.cache.expanduser(), scope=args.scope)
        client = MongoClient(args.mongo, serverSelectionTimeoutMS=5000)
        session = _session()
        names = None if args.no_names else (lambda ids: fetch_author_names(ids, session.get))
        data = export_hocaportal(client[args.db], venue_authors(works), rsg_rows(args.rsg.expanduser()),
                                 works, names)
        data["chunks_missing"] = len(missing)
        out = args.out.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            json.dump(data, fh)
        print(json.dumps({"links": len(data["links"]), "name_lookup": data["name_lookup"],
                          "name_lookup_error": data["name_lookup_error"],
                          "academics": len(data["academics"]),
                          "rsg_resolved": sum(1 for r in data["rsg"] if r["academic"]), "chunks_missing": len(missing)}))
        return 0
    summary = run(args.snapshot.expanduser(), args.cache.expanduser(), args.links.expanduser(), args.out.expanduser(),
                  args.scope)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
