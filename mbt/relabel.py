"""Sub-field labels from the titles published up to a cutoff year (Database paper, advisor 2026-11-11).

The collaborator recommender is tested on collaborations formed after the test cutoff (2020). Its
sub-field feature must therefore come from titles published by then, not from the current labels.
This module labels each catalogue member's bioinformatics titles up to the cutoff with the portal's
own method (``ollama/analyze_subfields_ollama.py`` of the portal repository: the same 21 areas,
definitions, prompt, model, shares and top areas, and the portal's excluded areas). Nothing is
written to the portal.

    python -m mbt.relabel --snapshot data/snapshots/<label> --derived data/derived/<label> \
        --portal-root ~/trbio-portal --cutoff 2020 --exclusions excluded_areas.json \
        --out data/labels/<label>/subfields_upto2020.jsonl

The output is one JSON line per member (yok_id, areas, shares, title counts and the per-title
labels as [year, area] pairs, without titles). A rerun skips the members already written, so an
interrupted job resumes.

The recommender is trained at earlier cutoffs (2011, 2014, 2017) as well, so each training split needs
labels from the titles up to its own cutoff. One run at the test cutoff therefore suffices:
``--derive-cutoffs`` recomputes shares and top areas from the stored per-title labels of the titles
published up to each cutoff, with the portal's own functions and no new model calls:

    python -m mbt.relabel --derive-from data/labels/<label>/subfields_titles_upto2020.jsonl \
        --derive-cutoffs 2011,2014,2017,2020 --portal-root ~/trbio-portal --exclusions excluded_areas.json \
        --out 'data/labels/<label>/derived_upto{cutoff}.jsonl'
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .dataset import bio_works, load, plausible_year

DEFAULT_MODEL = "gemma4:e4b"            # the portal's server model
DEFAULT_CUTOFF = 2020


def titles_up_to(rec: Dict[str, Any], flags: List[Dict[str, Any]], cutoff: int,
                 ref_year: int) -> List[Tuple[str, int]]:
    """(title, year) of the member's scored bioinformatics works published up to the cutoff."""
    out = []
    for work, _flag in bio_works(rec, flags):
        title = (work.get("title") or "").strip()
        year = plausible_year(work.get("year"), ref_year)
        if title and year is not None and year <= cutoff:
            out.append((title, year))
    return out


def label_member(titles: Sequence[Tuple[str, int]], aso: Any, client: Any, model: str,
                 excluded: Iterable[str] = ()) -> Dict[str, Any]:
    """The portal's per-title labelling, shares and top areas for one member's titles."""
    labels: List[Optional[str]] = []
    title_labels: List[List[Any]] = []
    latest: Dict[str, int] = {}
    answered, failed = 0, 0
    names = [t for t, _ in titles]
    years = [y for _, y in titles]
    size = aso.TITLE_LABEL_CHUNK
    for start in range(0, len(names), size):
        chunk = names[start:start + size]
        try:
            text = client.generate(model, aso.build_title_label_prompt(chunk), json_mode=True)
            chunk_labels = aso.parse_title_labels(text, len(chunk))
        except Exception:  # noqa: BLE001 -- a failed chunk is left out, as on the portal
            failed += 1
            continue
        labels.extend(chunk_labels)
        title_labels.extend([y, label] for y, label in zip(years[start:start + len(chunk)], chunk_labels))
        for area, year in aso.latest_years(chunk_labels, years[start:start + len(chunk)]).items():
            latest[area] = max(latest.get(area, year), year)
        answered += len(chunk)
    shares = aso.area_shares(labels, answered) if answered else {}
    skip = set(excluded)
    areas = aso.top_areas({a: s for a, s in shares.items() if a not in skip}, latest=latest) if shares else []
    return {"areas": areas, "shares": aso.share_list(shares, latest) if shares else [],
            "titles": len(names), "answered": answered, "failed_chunks": failed, "title_labels": title_labels}


def derive(row: Dict[str, Any], cutoff: int, aso: Any, excluded: Iterable[str] = ()) -> Dict[str, Any]:
    """Labels from the member's titles up to ``cutoff``, recomputed from the stored per-title labels
    exactly as ``label_member`` computes them (answered titles are the denominator)."""
    pairs = [(y, label) for y, label in row.get("title_labels") or [] if y is not None and y <= cutoff]
    labels = [label for _, label in pairs]
    years = [y for y, _ in pairs]
    shares = aso.area_shares(labels, len(pairs)) if pairs else {}
    latest = aso.latest_years(labels, years) if pairs else {}
    skip = set(excluded)
    areas = aso.top_areas({a: s for a, s in shares.items() if a not in skip}, latest=latest) if shares else []
    return {"yok_id": row["yok_id"], "cutoff": cutoff, "model": row.get("model"), "areas": areas,
            "shares": aso.share_list(shares, latest) if shares else [], "answered": len(pairs)}


def load_labels(path: Path) -> Dict[str, Set[str]]:
    """{yok_id: set of areas} from a relabel output file."""
    out: Dict[str, Set[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["yok_id"])] = set(row.get("areas") or [])
    return out


def _done(path: Path) -> Set[str]:
    return set(load_labels(path)) if path.exists() else set()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--derived", type=Path)
    ap.add_argument("--portal-root", required=True, type=Path)
    ap.add_argument("--derive-from", type=Path, default=None,
                    help="a labelling output with per-title labels; writes --out (with {cutoff}) per cutoff")
    ap.add_argument("--derive-cutoffs", default="", help="comma-separated cutoff years for --derive-from")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cutoff", type=int, default=DEFAULT_CUTOFF)
    ap.add_argument("--exclusions", type=Path, default=None, help="JSON list of the portal's excluded areas")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.portal_root.expanduser() / "ollama"))
    aso = importlib.import_module("analyze_subfields_ollama")
    client = aso.OllamaClient(host=args.host, timeout=args.timeout)
    excluded = json.loads(args.exclusions.read_text(encoding="utf-8")) if args.exclusions else []
    if args.derive_from:
        rows = [json.loads(line) for line in args.derive_from.expanduser().read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if any("title_labels" not in r for r in rows):
            ap.error("the --derive-from file has no per-title labels")
        for cutoff in [int(c) for c in args.derive_cutoffs.split(",") if c.strip()]:
            target = Path(str(args.out.expanduser()).format(cutoff=cutoff))
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(derive(row, cutoff, aso, excluded), ensure_ascii=False) + "\n")
            print(json.dumps({"cutoff": cutoff, "members": len(rows),
                              "with_areas": sum(1 for r in rows if derive(r, cutoff, aso, excluded)["areas"])}))
        return 0
    if not (args.snapshot and args.derived):
        ap.error("--snapshot and --derived are required for labelling")
    data = load(args.snapshot.expanduser(), args.derived.expanduser())
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out)
    members = [r for r in data.catalogue if r["yok_id"] not in done]
    print(json.dumps({"members": len(data.catalogue), "to_do": len(members), "cutoff": args.cutoff}), flush=True)
    for n, rec in enumerate(members, 1):
        titles = titles_up_to(rec, data.flags[rec["yok_id"]], args.cutoff, data.ref_year)
        row = {"yok_id": rec["yok_id"], "cutoff": args.cutoff, "model": args.model,
               **label_member(titles, aso, client, args.model, excluded)}
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if n % 10 == 0:
            print(json.dumps({"done": len(done) + n, "of": len(data.catalogue)}), flush=True)
    print("RELABEL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
