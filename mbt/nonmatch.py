"""Why YOK-listed works have no counterpart in the matched OpenAlex author (BIB revision, editor's comment 2).

The human panel's non-match sample (``mbt.annotation_tasks``: 30 matched members and every YOK-only scholarly
work of theirs, 844 works in snapshot 2026-12-03) is also labelled, in full, by model labellers with the
panel's seven reasons (``mbt.panel.NONMATCH``). This module gathers the evidence they see, from public data:

* the member's own lists: the closest title among the member's OpenAlex-only works (the same publication on
  both sides under a different title) and among the member's other YOK-side works (a repeated YOK record);
* OpenAlex: the work by DOI, else by a title search (the best hit whose title is at least ``HIT_SIM`` alike):
  its type, venue, year and language, whether the matched author is on it, and whether another author on it
  has the member's surname and first initial (a second author profile of the same person).

``fetch`` caches the OpenAlex answers (resumable; stops on refusal). ``evidence`` writes an anonymous file
for the labellers (sequential ids, no names, YOK ids or OpenAlex ids) with a deterministic reason
(``rule``) and a private key (sequential id -> "<yok_id>:<wid>"), both on the server. ``collect`` checks the
labellers' answers and writes ``nonmatch_models.json`` ({labeller: {"<yok_id>:<wid>": reason}}, read by
``mbt.panel``) next to the key, and a summary with counts only.

    python -m mbt.nonmatch fetch    --annotation data/annotation/L --snapshot S --cache data/openalex/nonmatch
    python -m mbt.nonmatch evidence --annotation data/annotation/L --snapshot S --cache data/openalex/nonmatch
    python -m mbt.nonmatch collect  --annotation data/annotation/L --labels DIR --out results/L/nonmatch
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .annotation_tasks import clean_doi
from .institutions import fold
from .openalex import work_key
from .panel import NONMATCH, majority_label, nominal
from .snapshot import load_snapshot
from .training import title_similarity

API = "https://api.openalex.org/works"
FIELDS = "id,doi,title,publication_year,type,language,authorships,primary_location"
DOI_BATCH = 50
SEARCH_HITS = 5
HIT_SIM = 0.9            # a title-search hit is the same work at this title similarity
SAME_SIM = 0.8           # one of the member's OpenAlex-only works is probably the same publication
REPEAT_SIM = 0.95        # another YOK record of the member repeats this one
SHOW_SIM = 0.5           # closest titles shown to the labellers from this similarity on
CONFERENCE_TYPES = {"proceedings", "proceedings-article", "conference-paper"}
SCHEMA = "trbio-nonmatch-evidence/1"


# ----------------------------------------------------------------------------- names and keys
def work_doi(work: Dict[str, Any]) -> str:
    """The work's DOI, lower case; '' when missing or unusable in an OpenAlex filter."""
    doi = clean_doi(work.get("doi")).lower()
    return doi if doi and not set(doi) & set(",|") else ""


def query_title(title: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", title or "").split())[:250]


def _author_key(value: Any) -> str:
    return str(value or "").rstrip("/").rsplit("/", 1)[-1]


def name_parts(name: str) -> Tuple[str, str]:
    """(surname, first initial) of an author name, folded ('Yilmaz, Ayse' and 'Ayse Yilmaz' alike)."""
    text = re.sub(r"\(.*?\)", " ", name or "")
    if "," in text:
        last, first = (fold(p).split() for p in text.split(",", 1))
        return (last[-1], first[0][0]) if last and first else ("", "")
    parts = fold(text).split()
    return (parts[-1], parts[0][0]) if len(parts) >= 2 else ("", "")


def same_name(member: str, author: str) -> bool:
    """The author's surname is one of the member's later names and the first initials agree."""
    tokens = fold(member).split()
    surname, initial = name_parts(author)
    return len(tokens) >= 2 and bool(surname) and surname in tokens[1:] and initial == tokens[0][0]


def slim(work: Dict[str, Any]) -> Dict[str, Any]:
    source = ((work.get("primary_location") or {}).get("source") or {})
    authors = []
    for a in work.get("authorships") or []:
        names = [a.get("raw_author_name"), (a.get("author") or {}).get("display_name")]
        authors.append({"id": _author_key((a.get("author") or {}).get("id")),
                        "names": sorted({n for n in names if n})})
    return {"id": work_key(work.get("id")), "doi": clean_doi(work.get("doi")).lower(),
            "title": work.get("title") or "", "year": work.get("publication_year"), "type": work.get("type") or "",
            "language": work.get("language") or "", "venue": source.get("display_name") or "",
            "venue_type": source.get("type") or "", "authors": authors}


# ----------------------------------------------------------------------------- OpenAlex (public data)
def read_cache(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _write_cache(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(dict(state, fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds")), fh)
    tmp.replace(path)


def _titles_to_search(entries: List[Dict[str, Any]], state: Dict[str, Any]) -> List[str]:
    out = set()
    for entry in entries:
        for w in entry["works"]:
            if state["doi"].get(work_doi(w)):
                continue
            q = query_title(w.get("title"))
            if q and q not in state["title"]:
                out.add(q)
    return sorted(out)


def fetch(entries: List[Dict[str, Any]], get: Callable[..., Any], path: Path, pause: float = 0.1,
          log: Callable[[str], None] = print) -> Dict[str, Any]:
    """DOIs in batches first, then a title search for every work without a DOI hit (resumable)."""
    from .recall import _get_json

    state = read_cache(path) if path.exists() else {"doi": {}, "title": {}}
    stopped = None
    dois = sorted({d for e in entries for d in (work_doi(w) for w in e["works"]) if d and d not in state["doi"]})
    try:
        for i in range(0, len(dois), DOI_BATCH):
            part = dois[i:i + DOI_BATCH]
            body = _get_json(get, {"filter": "doi:" + "|".join(part), "per_page": DOI_BATCH, "select": FIELDS},
                             url=API)
            found = {s["doi"]: s for s in (slim(r) for r in body.get("results") or [])}
            for d in part:
                state["doi"][d] = found.get(d)
            time.sleep(pause)
        _write_cache(path, state)
        for n, q in enumerate(_titles_to_search(entries, state), 1):
            body = _get_json(get, {"search": q, "per_page": SEARCH_HITS, "select": FIELDS}, url=API)
            state["title"][q] = [slim(r) for r in body.get("results") or []]
            if n % 50 == 0:
                _write_cache(path, state)
                log(f"nonmatch: {n} title searches")
            time.sleep(pause)
    except RuntimeError as exc:
        stopped = str(exc)
    _write_cache(path, state)
    return {"dois": len(state["doi"]), "dois_found": sum(1 for v in state["doi"].values() if v),
            "title_searches": len(state["title"]), "title_searches_left": len(_titles_to_search(entries, state)),
            "dois_left": len([d for d in dois if d not in state["doi"]]), "stopped_by": stopped}


# ----------------------------------------------------------------------------- evidence
def _closest(title: str, year: Optional[int], others: Iterable[Tuple[str, Optional[int]]]) -> Optional[Dict[str, Any]]:
    best = None
    for other, other_year in others:
        s = title_similarity(title, other)
        if best is None or s > best[0]:
            best = (s, other, other_year)
    if best is None:
        return None
    gap = (best[2] - year) if isinstance(best[2], int) and isinstance(year, int) else None
    return {"similarity": round(best[0], 3), "year_gap": gap, "title": best[1] if best[0] >= SHOW_SIM else None}


def _year(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hit(work: Dict[str, Any], cache: Dict[str, Any]) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """(looked up, how found, OpenAlex work)."""
    doi = work_doi(work)
    if doi and cache["doi"].get(doi):
        return True, "doi", cache["doi"][doi]
    q = query_title(work.get("title"))
    hits = cache["title"].get(q)
    if hits is None:
        return (doi in cache["doi"]) and not q, None, None
    scored = [(title_similarity(work.get("title") or "", h["title"]), -abs((_year(h["year"]) or 0) - (work.get("year") or 0)), h)
              for h in hits]
    scored = [s for s in scored if s[0] >= HIT_SIM]
    if not scored:
        return True, None, None
    return True, "title", max(scored, key=lambda s: (s[0], s[1]))[2]


def work_evidence(index: int, works: List[Dict[str, Any]], rec: Dict[str, Any], matched: str,
                  cache: Dict[str, Any]) -> Dict[str, Any]:
    work = works[index]
    title, year = work.get("title") or "", work.get("year")
    oa_only = [(str(w.get("title") or ""), _year(w.get("year"))) for w in rec.get("works") or []
               if w.get("source") == "openalex" and w.get("title")]
    repeats = [(w["title"], w.get("year"), False, j < index) for j, w in enumerate(works) if j != index]
    repeats += [(str(w.get("title") or ""), _year(w.get("year")), True, False) for w in rec.get("works") or []
                if w.get("source") == "both" and w.get("title")]
    rep = None
    for other, other_year, in_oa, earlier in repeats:
        s = title_similarity(title, other)
        if rep is None or s > rep["similarity"]:
            rep = {"similarity": round(s, 3), "matched_in_openalex": in_oa, "earlier_in_list": earlier,
                   "year_gap": (other_year - year) if isinstance(other_year, int) and isinstance(year, int) else None}
    looked_up, how, hit = _hit(work, cache)
    member = str((rec.get("personal") or {}).get("full_name") or "")
    oa: Dict[str, Any] = {"looked_up": looked_up, "found_by": how}
    if hit:
        others = [a for a in hit["authors"] if a["id"] != matched]
        oa.update({"title_similarity": round(title_similarity(title, hit["title"]), 3),
                   "title": hit["title"] if how == "doi" else None, "type": hit["type"], "venue": hit["venue"],
                   "venue_type": hit["venue_type"], "year": hit["year"], "language": hit["language"],
                   "authors": len(hit["authors"]),
                   "matched_author_on_work": any(a["id"] == matched for a in hit["authors"]),
                   "same_name_other_author": any(same_name(member, n) for a in others for n in a["names"])})
    return {"title": title, "year": year, "venue": work.get("venue") or "", "yok_type": work.get("type") or "",
            "has_doi": bool(clean_doi(work.get("doi"))),
            "member_openalex_only_works": len(oa_only),
            "closest_openalex_only_work": _closest(title, year, oa_only),
            "closest_other_yok_record": rep, "openalex": oa}


def rule(ev: Dict[str, Any]) -> Optional[str]:
    """A deterministic reason from the evidence (None while the OpenAlex lookup is missing)."""
    rep = ev.get("closest_other_yok_record")
    if rep and rep["similarity"] >= REPEAT_SIM and (rep["matched_in_openalex"] or rep["earlier_in_list"]):
        return "yok_record_error"
    same = ev.get("closest_openalex_only_work")
    if same and same["similarity"] >= SAME_SIM and (same["year_gap"] is None or abs(same["year_gap"]) <= 1):
        return "title_mismatch_same"
    oa = ev["openalex"]
    if oa.get("found_by"):
        if oa["matched_author_on_work"]:
            return "title_mismatch_same"
        return "oa_other_author" if oa["same_name_other_author"] else "oa_author_missing"
    if not oa.get("looked_up"):
        return None
    return "type_not_covered" if ev["yok_type"] in CONFERENCE_TYPES else "national_not_in_oa"


def evidence(entries: List[Dict[str, Any]], records: Dict[str, Dict[str, Any]],
             cache: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Anonymous evidence rows (ids n0001..) and the private key (id -> "<yok_id>:<wid>")."""
    rows, key = [], {}
    for entry in entries:
        rec = records[str(entry["yok_id"])]
        for i, work in enumerate(entry["works"]):
            sid = f"n{len(rows) + 1:04d}"
            ev = work_evidence(i, entry["works"], rec, entry.get("openalex") or "", cache)
            ev["rule"] = rule(ev)
            rows.append({"id": sid, **ev})
            key[sid] = f"{entry['yok_id']}:{work['wid']}"
    return rows, key


def evidence_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    oa = [r["openalex"] for r in rows]
    return {"works": len(rows), "looked_up": sum(1 for o in oa if o["looked_up"]),
            "found_by": dict(Counter(_lookup_state(o) for o in oa)),
            "rule": dict(Counter(r["rule"] or "pending" for r in rows))}


# ----------------------------------------------------------------------------- labellers' answers
def read_labels(directory: Path, ids: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """labeller -> {id: reason} from ``<labeller>.json`` files ({"labels": {id: reason}}); checked."""
    ids = set(ids)
    out = {}
    for path in sorted(Path(directory).glob("*.json")):
        labels = json.loads(path.read_text(encoding="utf-8"))["labels"]
        bad = sorted(k for k, v in labels.items() if k not in ids or v not in NONMATCH)
        if bad:
            raise ValueError(f"{path.name}: unknown ids or reasons, e.g. {bad[:3]}")
        out[path.stem] = labels
    return out


def _lookup_state(oa: Dict[str, Any]) -> str:
    """How a work's OpenAlex lookup ended: its ``found_by``, "not_found", or "pending" when not looked up yet.
    Rows without ``looked_up`` come from before the flag and were all looked up."""
    if oa.get("found_by"):
        return oa["found_by"]
    return "pending" if oa.get("looked_up") is False else "not_found"


def collect(labels: Dict[str, Dict[str, str]], key: Dict[str, str], rows: List[Dict[str, Any]]
            ) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    """(nonmatch_models for mbt.panel, summary with counts only)."""
    models = {name: {key[k]: v for k, v in lab.items()} for name, lab in sorted(labels.items())}
    stats = nominal(labels, NONMATCH) if labels else {}
    consensus = stats.pop("_consensus", {})
    rule_of = {r["id"]: r["rule"] for r in rows if r["rule"]}
    decided = {k: v for k, v in consensus.items() if v}
    by_type: Dict[str, Counter] = {}
    for r in rows:
        if decided.get(r["id"]):
            by_type.setdefault(r["yok_type"] or "unknown", Counter())[decided[r["id"]]] += 1
    # Step 171: a work not yet looked up is "pending", not "not_found"; the share found is over looked-up works.
    found = Counter(_lookup_state(r.get("openalex") or {}) for r in rows)
    looked = len(rows) - found["pending"]
    summary = {"works": len(rows), "members": len({v.split(":")[0] for v in key.values()}),
               "found_in_openalex_pct": round(100 * (looked - found["not_found"]) / looked, 1) if looked else None,
               "found_by": dict(found.most_common()),
               "labellers": sorted(labels), "labelled": {n: len(v) for n, v in labels.items()},
               **stats,
               "majority_reason_pct": {c: round(100 * n / len(decided), 1) for c, n in Counter(decided.values()).most_common()}
               if decided else {},
               "majority_reason_by_yok_type": {t: dict(c.most_common()) for t, c in sorted(by_type.items())},
               "rule_reason_pct": {c: round(100 * n / len(rule_of), 1) for c, n in Counter(rule_of.values()).most_common()}
               if rule_of else {}}
    shared = [k for k in decided if k in rule_of]
    if shared:
        summary["rule_vs_majority"] = {"works": len(shared),
                                       "agreement_pct": round(100 * sum(rule_of[k] == decided[k] for k in shared) / len(shared), 1)}
    for name, lab in sorted(labels.items()):
        common = [k for k in lab if k in rule_of]
        if common:
            summary.setdefault("rule_vs_labeller_agreement_pct", {})[name] = round(
                100 * sum(lab[k] == rule_of[k] for k in common) / len(common), 1)
    return models, summary


# ----------------------------------------------------------------------------- command line
def _entries(annotation: Path) -> List[Dict[str, Any]]:
    return json.loads((annotation / "nonmatch_all.json").read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "evidence", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--annotation", required=True, type=Path, help="data/annotation/<LABEL> (private)")
        if name in ("fetch", "evidence"):
            p.add_argument("--snapshot", required=True, type=Path)
            p.add_argument("--cache", required=True, type=Path)
        if name == "collect":
            p.add_argument("--labels", required=True, type=Path)
            p.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    folder = args.annotation.expanduser()
    entries = _entries(folder)
    if args.cmd in ("fetch", "evidence"):
        label = args.snapshot.expanduser().name
        path = args.cache.expanduser() / f"{label}.json.gz"
    if args.cmd == "fetch":
        from .recall import _session
        print(json.dumps(fetch(entries, _session().get, path, log=lambda m: print(m, flush=True))))
        return 0
    if args.cmd == "evidence":
        records = {str(r["yok_id"]): r for r in load_snapshot(args.snapshot.expanduser())}
        rows, key = evidence(entries, records, read_cache(path) if path.exists() else {"doi": {}, "title": {}})
        (folder / "nonmatch_evidence.json").write_text(json.dumps(
            {"schema": SCHEMA, "reasons": list(NONMATCH), "works": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        (folder / "nonmatch_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(json.dumps(evidence_summary(rows)))
        return 0
    rows = json.loads((folder / "nonmatch_evidence.json").read_text(encoding="utf-8"))["works"]
    key = json.loads((folder / "nonmatch_key.json").read_text(encoding="utf-8"))
    models, summary = collect(read_labels(args.labels.expanduser(), key), key, rows)
    (folder / "nonmatch_models.json").write_text(json.dumps(models, indent=1), encoding="utf-8")
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("works", "labellers", "labelled")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
