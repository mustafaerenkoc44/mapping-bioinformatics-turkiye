"""Build mbt/reference/universities_tr.csv from the Turkish Wikipedia university list.

Source: https://tr.wikipedia.org/wiki/Türkiye'deki_üniversiteler_listesi (CC BY-SA 4.0),
downloaded as wikitext with ``action=raw``. Columns: city, name, type (Devlet/Vakıf),
official founding year. Run: python tools/build_university_table.py unis.wiki
"""
import csv
import re
import sys
from pathlib import Path

LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def cell_text(cell):
    cell = re.sub(r'^\s*(rowspan|colspan)="?\d+"?\s*\|', "", cell.strip())
    cell = re.sub(r"<ref.*?(</ref>|/>)", "", cell)
    return cell.strip()


def link_name(text):
    m = LINK.search(text)
    if not m:
        return ""
    target, label = m.group(1), m.group(2)
    return (label or target).strip()


def parse(wikitext):
    body = wikitext.split("{|", 1)[1].split("|}", 1)[0]
    rows, city = [], ""
    for chunk in body.split("\n|-")[1:]:
        cells = []
        for line in chunk.strip("\n").split("\n"):
            if line.startswith("!"):
                cells = []
                break
            if line.startswith("|"):
                cells.extend(cell_text(c) for c in line[1:].split("||"))
            elif cells:
                cells[-1] += " " + line.strip()
        cells = [c for c in cells if c]
        if not cells:
            continue
        idx = next((i for i, c in enumerate(cells)
                    if re.search(r"(Devlet|Vakıf)\s*$", c) or c.strip() in ("Devlet", "Vakıf")), None)
        if idx is None or idx == 0:
            continue
        name = link_name(cells[idx - 1]) or cells[idx - 1]
        if idx >= 2:
            city = link_name(cells[idx - 2]) or cells[idx - 2]
        kind = "Devlet" if "Devlet" in cells[idx] else "Vakıf"
        years = re.findall(r"\b(1[89]\d\d|20\d\d)\b", " ".join(cells[idx + 1:]))
        name = re.sub(r"\s*\(.*?\)\s*$", "", name).strip()
        rows.append({"city": city, "name": name, "type": kind, "founded": years[-1] if years else ""})
    return rows


if __name__ == "__main__":
    rows = parse(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(__file__).resolve().parents[1] / "mbt" / "reference" / "universities_tr.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["city", "name", "type", "founded"], lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["city"], r["name"])))
    print(len(rows), "rows;", sum(r["type"] == "Devlet" for r in rows), "state;",
          sum(not r["founded"] for r in rows), "without year")
