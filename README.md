# Mapping Bioinformatics in Türkiye

Analysis code and manuscripts for two papers built on [trbio.info](https://trbio.info),
the portal of bioinformatics researchers in Türkiye:

1. **Landscape paper** (target: *Briefings in Bioinformatics*): a network-based review of
   the researchers, institutions and research themes of bioinformatics in Türkiye.
2. **Resource paper** (target: *Database*): TRBio as a curated knowledge base and network
   resource, with a collaborator recommender.

Authors: Mustafa Eren Koç, Ali Çakmak (Istanbul Technical University).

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
- Released data are aggregates and a de-identified co-authorship edge list: version 1.0 is
  archived on Zenodo, https://doi.org/10.5281/zenodo.24208634 (data CC BY 4.0, code MIT).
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
| `release/<label>/` | De-identified co-authorship network (CC BY 4.0) |

## License

Code: MIT (see `LICENSE`). `mbt/reference/universities_tr.csv` is derived from the Turkish
Wikipedia list of universities (CC BY-SA 4.0).
