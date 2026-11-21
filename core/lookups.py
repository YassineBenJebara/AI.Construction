"""Lookup tables that drive the rules.

Experts extend the checks by adding rows here – no rule code changes needed.
All keyword matching is case-insensitive and matches word parts ("Stahlbetondecke" contains "beton").
Values are starting points to verify with the mentors.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
# Normalise the many spellings of units found in real LVs to one canonical form.
UNIT_ALIASES: dict[str, str] = {
    "m3": "m3", "m³": "m3", "cbm": "m3", "kbm": "m3",
    "m2": "m2", "m²": "m2", "qm": "m2",
    "m": "m", "lfm": "m", "lfdm": "m", "lm": "m",
    "t": "t", "to": "t", "kg": "kg",
    "st": "St", "stk": "St", "stck": "St", "stück": "St", "stueck": "St",
    "psch": "psch", "pausch": "psch", "pauschal": "psch", "ps": "psch", "pau": "psch", "pa": "psch",
    "h": "h", "std": "h", "stunde": "h", "stunden": "h",
    "wo": "Wo", "woche": "Wo", "mt": "Mt", "mon": "Mt", "monat": "Mt", "d": "d", "tag": "d", "tg": "d",
    "l": "l", "ltr": "l",
}


def norm_unit(unit: str) -> str:
    u = (unit or "").strip().lower().rstrip(".")
    u = u.replace(" ", "")
    return UNIT_ALIASES.get(u, unit.strip())


# Material keyword -> allowed canonical units (R1.1). Order matters: first match wins,
# so put more specific keywords first (e.g. "schalung" before "beton").
UNITS_PER_MATERIAL: list[tuple[str, set[str]]] = [
    ("schalung", {"m2", "psch"}),
    ("betonstahl", {"t", "kg"}),
    ("bewehrung", {"t", "kg", "m2"}),        # mats can be measured in m2
    ("baustahlmatte", {"t", "kg", "m2"}),
    ("ortbeton", {"m3", "m2"}),              # slabs are sometimes priced per m2 with thickness
    ("aushub", {"m3", "m"}),                 # trench excavation is often priced per metre
    ("abdichtung", {"m2", "m", "St"}),
    ("anstrich", {"m2", "m"}),
    ("beschichtung", {"m2", "m"}),
    ("putz", {"m2"}),
    ("estrich", {"m2"}),
    ("rohr", {"m", "St"}),
    ("kabel", {"m", "St"}),                 # site cables are often counted per piece
    ("bordstein", {"m"}),
    ("fenster", {"St", "m2"}),
    ("baustelleneinrichtung", {"psch", "St", "Mt", "Wo", "d"}),
]

# Sane quantity range per canonical unit (R1.3): (min, max)
SANE_QTY_RANGE: dict[str, tuple[float, float]] = {
    "m3": (0.1, 200_000),
    "m2": (0.1, 500_000),
    "m": (0.1, 200_000),
    "t": (0.01, 20_000),
    "kg": (0.1, 2_000_000),
    "St": (1, 50_000),
    "psch": (1, 1),
    "h": (0.5, 20_000),
}

# Optional-item keywords in the text (R1.7), for files that don't set the GAEB flag
OPTIONAL_KEYWORDS = ["bedarfsposition", "eventualposition", "nur auf anordnung", "nach besonderer anordnung"]


def contains(text: str, keyword: str) -> bool:
    return keyword.lower() in (text or "").lower()


# Items starting with these words may use any unit (surcharges, rental, hourly work)
UNIT_CHECK_SKIP_WORDS = ["zulage", "vorhalten", "vorhaltung", "stundenlohn", "miete", "abschlag"]


def head_word(text: str) -> str:
    """First word of a short text, lower-case. In LV style the first word names the thing
    ('Edelstahl-Rohr DN 80', 'Grabenaushub ...'), so it's the best hint for the expected unit."""
    words = re.findall(r"[a-zäöüß\-]+", (text or "").lower())
    return words[0].strip("-") if words else ""


def head_match(text: str, table: list[tuple[str, set[str]]]):
    """Match a keyword only if the head word ENDS with it.

    German compounds put the core noun last: 'Grabenaushub' is an excavation,
    'Rohrhalter' is a bracket (not a pipe), 'Edelstahl-Rohr' is a pipe.
    """
    low = (text or "").lower()
    if any(low.startswith(w) or f" {w}" in low[:40] for w in UNIT_CHECK_SKIP_WORDS):
        return None
    head = head_word(text)
    for kw, val in table:
        if head.endswith(kw):
            return kw, val
    return None


def first_match(text: str, table: list[tuple[str, set[str]]]):
    low = (text or "").lower()
    for kw, val in table:
        if kw in low:
            return kw, val
    return None


_WORD = re.compile(r"[a-zäöüß0-9]+")


def tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())
