# Mapping Bioinformatics in Türkiye

Analysis code and manuscripts for two papers built on [trbio.info](https://trbio.info),
the portal of bioinformatics researchers in Türkiye:

1. **Landscape paper** (target: *Briefings in Bioinformatics*): a network-based review of
   the researchers, institutions and research themes of bioinformatics in Türkiye.
2. **Resource paper** (target: *Database*): TRBio as a curated knowledge base and network
   resource, with a collaborator recommender.

Authors: Mustafa Eren Koç, Ali Çakmak (Istanbul Technical University).

## Quick start: verify the published network offline

From the repository root, run this with Python 3.12 (standard library only):

```sh
python3 tools/verify_release.py
```

No network access, database or private snapshot is needed. The checker reads
the public [nodes](release/2026-11-01/coauthorship_nodes.csv)
and [edges](release/2026-11-01/coauthorship_edges.csv) and compares eight network
metrics with the [published core results](results/2026-11-01/network/network.json).
It prints both values and PASS or FAIL for each metric. Invalid inputs or a
mismatch give a nonzero exit code. This checks the network summary only.

**Why load the nodes first?** Rebuilding the graph from the edges alone would
omit 60 researchers with no co-authors in the network. The largest connected
component would then appear to cover 172/204 (84.3%). With all researchers
included, the published share is 172/264 (65.2%).

The default snapshot is fixed at 1 November 2026
([Zenodo v1.0](https://doi.org/10.5281/zenodo.24208634)).
The [live catalogue](https://trbio.info) can change. Use `--root PATH` for a
directory containing `release/` and `results/`, and `--snapshot LABEL` to select
another snapshot. When reporting a problem, include the release or snapshot
label, Python version and metric name. Please leave out private records.

## Reproducibility

Every number, table and figure is produced by code from one dated **snapshot** of the
trbio.info catalogue. When researchers are added or removed, take a new snapshot and run
the pipeline again; nothing is edited by hand.

```
python -m mbt.snapshot --portal-root ~/trbio-portal --out data/snapshots   # read-only export
python -m mbt.run --snapshot data/snapshots/<label>                         # all analyses
```

Each results directory records the snapshot label and checksum and the code commit that
produced it.

## Environment

Use the pinned environment on every machine (Python 3.12):

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt      # Windows: .venv\Scripts\python
.venv/bin/python -m pytest
```

## Data policy

- The snapshot contains personal data from public profiles (names, YÖK identifiers). It
  stays on the analysis server under `data/` and is never committed.
- Released data are aggregates and a de-identified co-publication edge list: version 1.0
  (snapshot 2026-11-01; the Database paper) https://doi.org/10.5281/zenodo.24208634 and
  version 1.1 (snapshot 2026-12-03; the revised BIB paper)
  https://doi.org/10.5281/zenodo.24784232; all versions:
  https://doi.org/10.5281/zenodo.24208633 (data CC BY 4.0, code MIT).
  Pseudonymous identifiers use a secret salt, so they cannot be mapped back to YÖK ids.
- The papers report results in aggregate and do not rank or name individuals.
  Processing follows KVKK (Turkish data-protection law).

## Layout

| Path | Contents |
|---|---|
| `mbt/` | Python package: snapshot export, data fetchers, analyses, figures |
| `tests/` | Unit tests (synthetic data, no network, no database) |
| `paper-bib/` | Landscape paper (LaTeX) |
| `paper-database/` | Resource paper (LaTeX) |
| `results/<label>/` | Aggregate results and figures of one snapshot |
| `tools/` | Reference styling, the OUP class, university table |
| `release/<label>/` | De-identified co-publication network (CC BY 4.0) |

## License

Code: MIT (see `LICENSE`). `mbt/reference/universities_tr.csv` is derived from the Turkish
Wikipedia list of universities (CC BY-SA 4.0).
