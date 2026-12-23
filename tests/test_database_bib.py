import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The analysis server receives mbt/, tests/ and tools/ only, without the paper sources.
needs_papers = pytest.mark.skipif(not (ROOT / "paper-bib" / "refs.bib").exists(), reason="paper sources absent")
spec = importlib.util.spec_from_file_location("journal_bibs", ROOT / "tools" / "journal_bibs.py")
journal_bibs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(journal_bibs)


def test_entries_split_by_braces():
    bib = "@article{a,\n  title = {{X}: y},\n  journal = {Data Intelligence}\n}\n@misc{web_b, title = {Z}}\n"
    out = journal_bibs.entries(bib)
    assert set(out) == {"a", "web_b"}
    assert out["a"].endswith("}") and "Data Intelligence" in out["a"]
    assert "{Data Intell}" in journal_bibs.styled(out["a"], "a")


def _entries(text):
    head, *rest = ("\n" + text).split("\n@")
    return head.strip(), sorted(e.strip() for e in rest)


@needs_papers
def test_generated_reference_files_are_current():
    source = journal_bibs.entries(journal_bibs.SOURCE.read_text(encoding="utf-8"))
    for target in journal_bibs.TARGETS.values():
        # The entries must be the generator's; their order in the file may differ (the reference list follows the
        # citations), so that moving a citation in the text does not require a new .bib on Overleaf (Step 184).
        committed, built = target["out"].read_text(encoding="utf-8"), journal_bibs.build(target, source)
        assert _entries(committed) == _entries(built)


@needs_papers
def test_database_paper_cites_no_web_pages():
    tex = (ROOT / "paper-database" / "main.tex").read_text(encoding="utf-8")
    keys = journal_bibs.cited_keys(tex)
    assert keys and not [k for k in keys if k.startswith("web_")]
