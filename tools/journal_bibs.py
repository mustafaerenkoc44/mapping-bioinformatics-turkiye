"""Write the journal-styled reference files of both papers from paper-bib/refs.bib.

paper-bib/refs.bib is the single checked source (paper-bib/reference_check.md). Each paper gets a
generated copy holding only the works it cites, with journal names abbreviated:

- paper-bib/refs_bib.bib       Briefings in Bioinformatics (web pages allowed in the references)
- paper-database/refs.bib      Database (web pages are cited in the text, not in the references)

    python tools/journal_bibs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper-bib" / "refs.bib"
TARGETS = {
    "bib": {"tex": [ROOT / "paper-bib" / "main.tex", ROOT / "paper-bib" / "supplementary.tex"],
            "out": ROOT / "paper-bib" / "refs_bib.bib", "web": True},
    "database": {"tex": [ROOT / "paper-database" / "main.tex"],
                 "out": ROOT / "paper-database" / "refs.bib", "web": False},
}

# NLM Catalog abbreviations (MedlineTA, looked up by ISSN on 2026-11-02), written without full
# stops as in both journals' examples. The Manchester School has no NLM abbreviation.
ABBREV = {
    # Added 2026-11-11 for the Database paper's new references (NLM where listed, otherwise ISO 4).
    "ACM SIGMOD Record": "SIGMOD Rec",
    "ACM Transactions on Knowledge Discovery from Data": "ACM Trans Knowl Discov Data",
    "Annual Review of Information Science and Technology": "Annu Rev Inf Sci Technol",
    "Applied Sciences": "Appl Sci",
    "Database": "Database (Oxford)",
    "Foundations and Trends in Information Retrieval": "Found Trends Inf Retr",
    "Journal of Information Science": "J Inf Sci",
    "Physica A: Statistical Mechanics and its Applications": "Physica A",
    "Physical Review E": "Phys Rev E",
    "PLoS Biology": "PLoS Biol",
    # Added 2026-12-03 for the BIB revision's Discussion (NLM where listed, otherwise ISO 4).
    "Biology": "Biology (Basel)",
    r"Chaos, Solitons \& Fractals": "Chaos Solitons Fractals",
    # Added 2026-12-08 for the human panel's agreement statistics (NLM Catalog, by ISSN).
    "British Journal of Mathematical and Statistical Psychology": "Br J Math Stat Psychol",
    "Journal of Clinical Epidemiology": "J Clin Epidemiol",
    "Briefings in Bioinformatics": "Brief Bioinform",
    "Bioinformatics": "Bioinformatics",
    "Data Intelligence": "Data Intell",
    "F1000Research": "F1000Res",
    "Genome Research": "Genome Res",
    "Journal of Data and Information Science": "J Data Inf Sci",
    "Journal of Open Source Software": "J Open Source Softw",
    "Journal of Statistical Mechanics: Theory and Experiment": "J Stat Mech",
    "Journal of the American Society for Information Science and Technology": "J Am Soc Inf Sci Technol",
    "Learned Publishing": "Learn Publ",
    "Nature": "Nature",
    "Nature Physics": "Nat Phys",
    "PLoS Computational Biology": "PLoS Comput Biol",
    "PLOS ONE": "PLoS One",
    "Proceedings of the National Academy of Sciences": "Proc Natl Acad Sci U S A",
    "Quantitative Science Studies": "Quant Sci Stud",
    "Science": "Science",
    "Scientometrics": "Scientometrics",
    "Social Networks": "Soc Networks",
    "The European Physical Journal B": "Eur Phys J B",
    "The Manchester School": "The Manchester School",
    "The Review of Economics and Statistics": "Rev Econ Stat",
    "Trends in Biotechnology": "Trends Biotechnol",
    "Turkish Journal of Biochemistry": "Turk Biyokim Derg",
    "Turkish Journal of Ophthalmology": "Turk J Ophthalmol",
}
UNABBREVIATED = ("arXiv preprint",)  # preprint servers keep their name


def cited_keys(tex: str) -> list[str]:
    keys: list[str] = []
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in keys:
                keys.append(k)
    return keys


def entries(bib: str) -> dict[str, str]:
    """Split a .bib file into {key: entry text} by brace matching."""
    out: dict[str, str] = {}
    for m in re.finditer(r"@\w+\{([^,\s]+),", bib):
        depth, i = 0, m.start()
        while True:
            c = bib[i]
            depth += c == "{"
            depth -= c == "}"
            i += 1
            if c == "}" and depth == 0:
                break
        out[m.group(1)] = bib[m.start():i]
    return out


def styled(entry: str, key: str) -> str:
    journal = re.search(r"journal\s*=\s*\{(.*?)\}", entry)
    if not journal or journal.group(1).startswith(UNABBREVIATED):
        return entry
    name = journal.group(1)
    if name not in ABBREV:
        sys.exit(f"{key}: add an abbreviation for {name!r}")
    return entry.replace(journal.group(0), journal.group(0).replace(name, ABBREV[name]))


def build(target: dict, source: dict[str, str]) -> str:
    keys: list[str] = []
    for tex in target["tex"]:
        keys += [k for k in cited_keys(tex.read_text(encoding="utf-8")) if k not in keys]
    parts = [f"% Generated by tools/journal_bibs.py from paper-bib/refs.bib. Do not edit by hand.\n"]
    for key in keys:
        entry = source.get(key)
        if entry is None:
            sys.exit(f"{key}: not in {SOURCE.name}")
        if entry.lower().startswith("@misc") and not target["web"]:
            sys.exit(f"{key}: web pages are cited in the text in this journal, not in the references")
        parts.append(styled(entry, key) + "\n")
    return "\n".join(parts)


def main() -> int:
    source = entries(SOURCE.read_text(encoding="utf-8"))
    for name, target in TARGETS.items():
        target["out"].write_text(build(target, source), encoding="utf-8", newline="\n")
        print(f"wrote {target['out'].relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
