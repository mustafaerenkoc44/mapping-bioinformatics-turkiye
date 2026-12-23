"""Task file for the human panel on trbio.info (BIB-26-2904 major revision, 2026-12).

The advisor asked for two experts to label (1) whether every included researcher does
bioinformatics research, (2) the top areas of 50 random researchers, (3) whether 100 random
OpenAlex identity matches are correct, and (4) why the YOK-listed works of 30 random academics
have no counterpart in their OpenAlex author record. The labels are collected on trbio.info
(annotator role, portal Step 363); this module draws the seeded samples from one snapshot and
writes the file the portal admin imports (``trbio-annotation-tasks/1``).

Populations:

* ``bio``      every catalogue member, in a seeded random order;
* ``areas``    ``N_AREAS`` catalogue members (simple random sample);
* ``identity`` ``N_IDENTITY`` members with a matched OpenAlex author;
* ``nonmatch`` ``N_NONMATCH`` matched members with at least ``MIN_YOK_WORKS`` YOK-side scholarly
               works (the population of the overlap measure in ``mbt.identity``) and at least one
               YOK-only work; each item lists all of that member's YOK-only scholarly works
               (owner's decision 2026-12-03), up to the portal's limit ``PANEL_WORKS``.

The task file holds YOK ids and work titles, so it stays on the analysis server and the owner's
computer and is never committed. ``summary`` (counts only) can be committed.

    python -m mbt.annotation_tasks --snapshot S --derived D --out ~/trbio-papers/data/annotation
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .dataset import Data, load, plausible_year
from .identity import MIN_YOK_WORKS, SCHOLARLY_TYPES, overlap
from .identity_check import openalex_key

SCHEMA = "trbio-annotation-tasks/1"
SEED = 20261203
N_AREAS = 50
N_IDENTITY = 100
N_NONMATCH = 30
PANEL_WORKS = 400                    # the portal's per-item limit; owner 2026-12-03: the panel gets every work
OPENALEX_RE = re.compile(r"A[0-9]{4,12}\Z")
YOK_ID_RE = re.compile(r"[0-9]{1,12}\Z")
DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
TASK_SEEDS = {"bio": 0, "areas": 1, "identity": 2, "nonmatch": 3}


def matched_key(rec: Dict[str, Any]) -> str:
    """The OpenAlex author key in the form the portal accepts, or ''."""
    key = openalex_key(rec)
    return key if OPENALEX_RE.fullmatch(key) else ""


def clean_doi(value: Any) -> str:
    text = str(value or "").strip()
    for prefix in DOI_PREFIXES:
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
    return text if re.fullmatch(r"10\.[0-9]{4,9}/\S{1,200}", text) else ""


def nonmatch_works(rec: Dict[str, Any], ref_year: int) -> List[Dict[str, Any]]:
    """The member's YOK-only scholarly works, newest first, with stable per-item ids."""
    rows = []
    for w in rec.get("works") or []:
        if w.get("source") != "yok" or (w.get("type") or "") not in SCHOLARLY_TYPES:
            continue
        title = " ".join(str(w.get("title") or "").split())
        if not title:
            continue
        rows.append({"title": title[:600], "year": plausible_year(w.get("year"), ref_year),
                     "venue": " ".join(str(w.get("venue") or "").split())[:200],
                     "type": str(w.get("type") or "")[:40],
                     "doi": clean_doi((w.get("ids") or {}).get("doi") if isinstance(w.get("ids"), dict) else "")})
    rows.sort(key=lambda r: (-(r["year"] or 0), r["title"].casefold()))
    return [dict(row, wid=f"w{i}") for i, row in enumerate(rows, 1)]


def panel_works(works: List[Dict[str, Any]], cap: int, seed: int) -> List[Dict[str, Any]]:
    """At most ``cap`` works for the human panel: a seeded random subset in the original order.

    The work ids are those of the member's full list, so the panel's labels line up with the
    model-assisted labels of every work. With ``PANEL_WORKS`` at the portal's limit (owner's decision
    2026-12-03: every work goes to the panel) this only guards the import."""
    if len(works) <= cap:
        return list(works)
    keep = set(random.Random(seed).sample(range(len(works)), cap))
    return [w for i, w in enumerate(works) if i in keep]


def populations(data: Data) -> Dict[str, List[Dict[str, Any]]]:
    members = sorted((r for r in data.catalogue if YOK_ID_RE.fullmatch(str(r.get("yok_id") or ""))),
                     key=lambda r: int(r["yok_id"]))
    matched = [r for r in members if matched_key(r)]
    eligible = [r for r in matched
                if overlap(r)["yok_side"] >= MIN_YOK_WORKS and nonmatch_works(r, data.ref_year)]
    return {"bio": members, "areas": members, "identity": matched, "nonmatch": eligible}


def _draw(pool: List[Dict[str, Any]], n: Optional[int], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    if n is None:
        picked = list(pool)
        rng.shuffle(picked)
        return picked
    return rng.sample(pool, min(n, len(pool)))


def build(data: Data, seed: int = SEED) -> Dict[str, Any]:
    pops = populations(data)
    sizes = {"bio": None, "areas": N_AREAS, "identity": N_IDENTITY, "nonmatch": N_NONMATCH}
    described = {
        "bio": "every catalogue member (seeded random order)",
        "areas": f"simple random sample of {N_AREAS} catalogue members",
        "identity": f"simple random sample of {N_IDENTITY} members with a matched OpenAlex author",
        "nonmatch": (f"simple random sample of {N_NONMATCH} matched members with >= {MIN_YOK_WORKS} YOK-side "
                     f"scholarly works and >= 1 YOK-only work; all their YOK-only scholarly works "
                     f"(at most {PANEL_WORKS}, the portal's limit)"),
    }
    tasks = []
    for key in ("bio", "areas", "identity", "nonmatch"):
        task_seed = seed + TASK_SEEDS[key]
        items = []
        for rec in _draw(pops[key], sizes[key], task_seed):
            item: Dict[str, Any] = {"yok_id": str(rec["yok_id"])}
            if key in ("identity", "nonmatch"):
                item["openalex"] = matched_key(rec)
            if key == "nonmatch":
                item["works"] = panel_works(nonmatch_works(rec, data.ref_year), PANEL_WORKS,
                                            task_seed + int(rec["yok_id"]))
            items.append(item)
        tasks.append({"key": key, "seed": task_seed, "population": described[key], "items": items})
    return {"schema": SCHEMA, "snapshot": data.label, "generated_by": "mbt.annotation_tasks",
            "tasks": tasks}


def summary(payload: Dict[str, Any], data: Data) -> Dict[str, Any]:
    """Counts only (no ids, no titles): safe to commit."""
    pops = populations(data)
    out: Dict[str, Any] = {"schema": payload["schema"], "snapshot": payload["snapshot"], "tasks": {}}
    for task in payload["tasks"]:
        row = {"seed": task["seed"], "population": len(pops[task["key"]]), "items": len(task["items"])}
        if task["key"] == "nonmatch":
            counts = [len(i["works"]) for i in task["items"]]
            by_id = {str(r["yok_id"]): r for r in pops["nonmatch"]}
            full = [len(nonmatch_works(by_id[i["yok_id"]], data.ref_year)) for i in task["items"]]
            row.update(works=sum(counts), works_min=min(counts, default=0), works_max=max(counts, default=0),
                       works_all=sum(full), members_capped=sum(1 for n in full if n > PANEL_WORKS))
        out["tasks"][task["key"]] = row
    return out


def nonmatch_all(payload: Dict[str, Any], data: Data) -> List[Dict[str, Any]]:
    """The non-match sample with every YOK-only work (same ids), for the model-assisted labelling."""
    by_id = {str(r["yok_id"]): r for r in populations(data)["nonmatch"]}
    task = next(t for t in payload["tasks"] if t["key"] == "nonmatch")
    return [{"yok_id": i["yok_id"], "openalex": i["openalex"],
             "works": nonmatch_works(by_id[i["yok_id"]], data.ref_year)} for i in task["items"]]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--out", required=True, help="private folder; <out>/<label>/ is created")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    data = load(Path(args.snapshot), Path(args.derived))
    payload = build(data, args.seed)
    folder = Path(args.out) / data.label
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "annotation_tasks.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    (folder / "nonmatch_all.json").write_text(
        json.dumps(nonmatch_all(payload, data), ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    counts = summary(payload, data)
    (folder / "annotation_tasks.summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
