"""Run every analysis on one snapshot and write ``results/<label>/``.

    python -m mbt.run --snapshot data/snapshots/<label> --derived data/derived/<label> \
        --openalex data/openalex/works/<label> --out results

Each module writes its tables under ``results/<label>/<module>/`` and returns headline
numbers; they are collected in ``results/<label>/summary.json`` with the provenance
(snapshot checksum, work-flag checksum, code commit). Only aggregates are written.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import (census, dataset, gender, identity, impact, international, layers, linkpred, multiplex, network,
               oa_areas, robustness, sensitivity, temporal, tools_registry, topics, training, universities)

MODULES: Dict[str, Callable] = {
    "census": census.run,
    "network": network.run,
    "universities": universities.run,
    "training": training.run,
    "topics": topics.run,
    "layers": layers.run,
    "international": international.run,
    "temporal": temporal.run,
    "impact": impact.run,
    "linkpred": linkpred.run,
    "sensitivity": sensitivity.run,
    "robustness": robustness.run,
    "multiplex": multiplex.run,
    "oa_areas": oa_areas.run,
    "gender": gender.run,
    "tools": tools_registry.run,
    "identity": identity.run,
}

# Provenance fields copied from the snapshot manifest (no personal or account data).
PROVENANCE_KEYS = ("label", "created_at", "portal_commit", "records", "in_catalog", "researchers_sha256")
CONFIG_KEYS = ("min_score", "w_field", "w_article", "w_proceedings", "w_patent", "w_thesis",
               "q1_mult", "q2_mult", "q3_mult", "q4_mult")


def code_commit() -> str:
    path = Path(__file__).resolve().parents[1] / "COMMIT"
    return path.read_text().strip() if path.exists() else "working-tree"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--derived", required=True, type=Path)
    ap.add_argument("--openalex", type=Path, default=None, help="data/openalex/works/<label>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--subfield-labels", type=Path, default=None,
                    help="mbt.relabel output used by linkpred (labels from titles up to the test cutoff)")
    args = ap.parse_args(argv)

    data = dataset.load(args.snapshot.expanduser(), args.derived.expanduser(),
                        args.openalex.expanduser() if args.openalex else None)
    root = args.out.expanduser() / data.label
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for name, fn in MODULES.items():
        if args.only and name not in args.only:
            continue
        extra = {"subfield_labels": args.subfield_labels.expanduser()} if name == "linkpred" and args.subfield_labels else {}
        summary[name] = fn(data, root / name, **extra)
        print(name, json.dumps(summary[name], ensure_ascii=False))
    config = data.manifest.get("scoring_config") or {}
    summary["provenance"] = {
        **{k: data.manifest.get(k) for k in PROVENANCE_KEYS},
        "scoring_config": {k: config.get(k) for k in CONFIG_KEYS},
        "work_flags_sha256": data.flags_manifest.get("work_flags_sha256"),
        "ref_year": data.ref_year,
        "code_commit": code_commit(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
