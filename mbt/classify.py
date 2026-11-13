"""Explicit, reviewable mappings: academic rank and department category.

Rules work on the YOK faculty/department text, folded to ASCII upper case. The first
matching rule wins; the order is part of the definition and is tested.
"""
from __future__ import annotations

from typing import List, Tuple

from .institutions import fold

RANKS = {
    "PROFESOR": "Professor",
    "DOCENT": "Associate professor",
    "DOKTOR OGRETIM UYESI": "Assistant professor",
    "OGRETIM GOREVLISI": "Lecturer",
    "ARASTIRMA GOREVLISI": "Research assistant",
}
RANK_ORDER = ["Professor", "Associate professor", "Assistant professor", "Lecturer", "Research assistant", "Other"]


def rank(title: str) -> str:
    key = fold(title)
    for prefix, label in RANKS.items():
        if key == prefix or key.startswith(prefix + " "):
            return label
    return "Other"


# (category, keywords matched against the folded department text)
DEPARTMENT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Computer science & informatics", ("BILGISAYAR", "YAZILIM", "BILISIM", "YAPAY ZEKA", "VERI BILIMI",
                                        "VERI MUHENDISLIGI", "ENFORMATIK")),
    ("Medicine & pharmacy", ("TIP BILIMLERI", "ECZACILIK", "ONKOLOJI", "PEDIATRIK", "NOROGENETIK",
                             "TIBBI HIZMETLER")),
    ("Molecular biology, genetics & biology", ("MOLEKULER BIYOLOJI", "BIYOLOJI BOLUMU", "BIYOLOJIK BILIMLER")),
    ("Bioengineering & biotechnology", ("BIYOMUHENDISLIK", "BIYOTEKNOLOJI", "BIYOMEDIKAL", "BIYOMEKANIK",
                                        "GENOM", "BIYOTIP", "GENETIK MUHENDISLIGI", "KIMYA BIYOLOJI")),
    ("Other engineering", ("MUHENDISLIGI", "MUHENDISLIK BOLUMU", "MEKATRONIK", "ELEKTRIK")),
    ("Mathematics, statistics & physical sciences", ("MATEMATIK", "ISTATISTIK", "FIZIK", "KIMYA BOLUMU")),
    ("Agriculture & forestry", ("BITKISEL", "ORMANCILIK", "TARIM", "ZIRAAT")),
]
DEPARTMENT_ORDER = [c for c, _ in DEPARTMENT_RULES] + ["Other"]

# Method developers vs method users ("two cultures"); bioengineering sits in between.
CULTURE = {
    "Computer science & informatics": "Computational",
    "Other engineering": "Computational",
    "Mathematics, statistics & physical sciences": "Computational",
    "Bioengineering & biotechnology": "Hybrid",
    "Molecular biology, genetics & biology": "Life sciences & medicine",
    "Medicine & pharmacy": "Life sciences & medicine",
    "Agriculture & forestry": "Life sciences & medicine",
    "Other": "Other",
}


def department_category(faculty: str, department: str) -> str:
    dep = fold(department)
    for text in (dep, fold(faculty)):
        if not text:
            continue
        for category, keys in DEPARTMENT_RULES:
            if any(k in text for k in keys):
                return category
    if "TIP FAKULTESI" in fold(faculty):
        return "Medicine & pharmacy"
    return "Other"
