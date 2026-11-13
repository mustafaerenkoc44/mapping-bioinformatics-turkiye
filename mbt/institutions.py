"""Turkish universities: name matching, city, NUTS-1 region, state/foundation type, founding year.

Reference table: ``mbt/reference/universities_tr.csv`` (built by
``tools/build_university_table.py`` from the Turkish Wikipedia list, CC BY-SA 4.0).
"""
from __future__ import annotations

import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

REFERENCE = Path(__file__).resolve().parent / "reference" / "universities_tr.csv"

# Statistical regions, level 1 (IBBS-1 / NUTS-1), by province.
NUTS1 = {
    "TR1 Istanbul": ["İstanbul"],
    "TR2 West Marmara": ["Tekirdağ", "Edirne", "Kırklareli", "Balıkesir", "Çanakkale"],
    "TR3 Aegean": ["İzmir", "Aydın", "Denizli", "Muğla", "Manisa", "Afyonkarahisar", "Kütahya", "Uşak"],
    "TR4 East Marmara": ["Bursa", "Eskişehir", "Bilecik", "Kocaeli", "Sakarya", "Düzce", "Bolu", "Yalova"],
    "TR5 West Anatolia": ["Ankara", "Konya", "Karaman"],
    "TR6 Mediterranean": ["Antalya", "Isparta", "Burdur", "Adana", "Mersin", "Hatay", "Kahramanmaraş", "Osmaniye"],
    "TR7 Central Anatolia": ["Kırıkkale", "Aksaray", "Niğde", "Nevşehir", "Kırşehir", "Kayseri", "Sivas", "Yozgat"],
    "TR8 West Black Sea": ["Zonguldak", "Karabük", "Bartın", "Kastamonu", "Çankırı", "Sinop", "Samsun", "Tokat",
                           "Çorum", "Amasya"],
    "TR9 East Black Sea": ["Trabzon", "Ordu", "Giresun", "Rize", "Artvin", "Gümüşhane"],
    "TRA Northeast Anatolia": ["Erzurum", "Erzincan", "Bayburt", "Ağrı", "Kars", "Iğdır", "Ardahan"],
    "TRB Central East Anatolia": ["Malatya", "Elazığ", "Bingöl", "Tunceli", "Van", "Muş", "Bitlis", "Hakkâri"],
    "TRC Southeast Anatolia": ["Gaziantep", "Adıyaman", "Kilis", "Şanlıurfa", "Diyarbakır", "Mardin", "Batman",
                               "Şırnak", "Siirt"],
}

# Former or variant names used in YOK profiles -> current name in the reference table.
ALIASES = {
    "ULUDAG UNIVERSITESI": "BURSA ULUDAG UNIVERSITESI",
    "BULENT ECEVIT UNIVERSITESI": "ZONGULDAK BULENT ECEVIT UNIVERSITESI",
    "CELAL BAYAR UNIVERSITESI": "MANISA CELAL BAYAR UNIVERSITESI",
    "CUMHURIYET UNIVERSITESI": "SIVAS CUMHURIYET UNIVERSITESI",
    "MUSTAFA KEMAL UNIVERSITESI": "HATAY MUSTAFA KEMAL UNIVERSITESI",
    "ADNAN MENDERES UNIVERSITESI": "AYDIN ADNAN MENDERES UNIVERSITESI",
    "YUZUNCU YIL UNIVERSITESI": "VAN YUZUNCU YIL UNIVERSITESI",
    "ABANT IZZET BAYSAL UNIVERSITESI": "BOLU ABANT IZZET BAYSAL UNIVERSITESI",
    "BILKENT UNIVERSITESI": "IHSAN DOGRAMACI BILKENT UNIVERSITESI",
    "NAMIK KEMAL UNIVERSITESI": "TEKIRDAG NAMIK KEMAL UNIVERSITESI",
    "SUTCU IMAM UNIVERSITESI": "KAHRAMANMARAS SUTCU IMAM UNIVERSITESI",
    "MEHMET AKIF ERSOY UNIVERSITESI": "BURDUR MEHMET AKIF ERSOY UNIVERSITESI",
    "NIGDE UNIVERSITESI": "NIGDE OMER HALISDEMIR UNIVERSITESI",
    "ERZINCAN UNIVERSITESI": "ERZINCAN BINALI YILDIRIM UNIVERSITESI",
    "ACIBADEM MEHMET ALI AYDINLAR UNIVERSITESI": "ACIBADEM UNIVERSITESI",
    "BEZM I ALEM VAKIF UNIVERSITESI": "BEZMIALEM VAKIF UNIVERSITESI",
    "FATIH SULTAN MEHMET VAKIF UNIVERSITESI": "FATIH SULTAN MEHMET UNIVERSITESI",
    "OKAN UNIVERSITESI": "ISTANBUL OKAN UNIVERSITESI",
    "ISTANBUL KEMERBURGAZ UNIVERSITESI": "ALTINBAS UNIVERSITESI",
}


# English names that do not follow word by word from the Turkish name.
UNI_EN = {"ORTA DO\u011eU TEKN\u0130K \u00dcN\u0130VERS\u0130TES\u0130": "Middle East Technical University",
          "\u0130HSAN DO\u011eRAMACI B\u0130LKENT \u00dcN\u0130VERS\u0130TES\u0130": "Bilkent University"}


def english_university(name: str) -> str:
    """English name of a Turkish university in plain Unicode ("MARMARA \u00dcN\u0130VERS\u0130TES\u0130" -> "Marmara University")."""
    if name in UNI_EN:
        return UNI_EN[name]

    def part(w: str) -> str:
        low = w.replace("I", "\u0131").replace("\u0130", "i").lower()
        return {"i": "\u0130", "\u0131": "I"}.get(low[:1], low[:1].upper()) + low[1:]

    text = " ".join("-".join(part(p) for p in w.split("-")) for w in (name or "").split())
    for tr, en in (("Teknik \u00dcniversitesi", "Technical University"),
                   ("Bilim Ve Teknoloji \u00dcniversitesi", "Science and Technology University"),
                   ("\u00dcniversitesi", "University"), ("\u0130stanbul", "Istanbul")):
        text = text.replace(tr, en)
    return text


def fold(name: str) -> str:
    """Upper-case ASCII fold that treats Turkish dotted/dotless i correctly."""
    s = (name or "").replace("i", "İ").replace("ı", "I").upper()
    s = s.replace("İ", "I")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def table() -> Dict[str, Dict[str, str]]:
    region = {fold(city): reg for reg, cities in NUTS1.items() for city in cities}
    out = {}
    with REFERENCE.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row = dict(row)
            row["region"] = region.get(fold(row["city"]), "")
            row["type_en"] = "state" if row["type"] == "Devlet" else "foundation"
            out[fold(row["name"])] = row
    return out


def lookup(name: str) -> Optional[Dict[str, str]]:
    """Reference row for a Turkish university name as YOK writes it, else None."""
    key = fold(name)
    key = ALIASES.get(key, key)
    return table().get(key)
