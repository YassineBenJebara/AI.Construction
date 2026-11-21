"""Round 1 – simple, exact checks (plain code, no AI).

Each rule takes a BoQ and returns a list of Risk objects.
`run_round1(boq)` runs them all and returns findings sorted by rule and OZ.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from core.lookups import (
    OPTIONAL_KEYWORDS,
    SANE_QTY_RANGE,
    UNITS_PER_MATERIAL,
    head_match,
    norm_unit,
)
from core.models import BoQ, Item, Risk

STAGE = 1


# ---------------------------------------------------------------------------
# R1.1 Unit fits the material
# ---------------------------------------------------------------------------
def r1_1_unit_fits_material(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        match = head_match(it.short_text, UNITS_PER_MATERIAL)  # head word = what the item IS
        if not match or not it.unit:
            continue
        keyword, allowed = match
        unit = norm_unit(it.unit)
        if unit not in allowed:
            out.append(Risk(
                rule_id="R1.1", stage=STAGE, oz=it.oz,
                title="Unit doesn't fit the material",
                reason=f"'{keyword}' is usually measured in {', '.join(sorted(allowed))}, "
                       f"but this item uses '{it.unit}'. Possible typo or unclear scope.",
                obvious=True, tag="ask",
                question=f"Pos. {it.oz} ({it.short_text[:60]}): Bitte bestätigen Sie die Mengeneinheit "
                         f"'{it.unit}'. Üblich wäre {', '.join(sorted(allowed))}.",
            ))
    return out


# ---------------------------------------------------------------------------
# R1.2 Quantity missing or zero
# ---------------------------------------------------------------------------
def r1_2_missing_quantity(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        if it.item_type == "optional":
            continue  # optional items sometimes legitimately have no quantity
        if it.qty is None or it.qty == 0:
            later = re.search(r"abrechnung (erfolgt )?nach|nach aufma|nach stahllisten", it.text, re.I)
            out.append(Risk(
                rule_id="R1.2", stage=STAGE, oz=it.oz,
                title="Quantity missing or zero",
                reason=("No quantity given; it will be measured later (\"" + later.group(0) + "\"). "
                        "Your unit price must cover any amount, and the item adds €0 to your total, "
                        "so it doesn't count in the price comparison." if later else
                        "This item has no quantity, so it can't be priced into the total."),
                obvious=True, tag="ask",
                question=f"Pos. {it.oz} ({it.short_text[:60]}): Die Menge fehlt bzw. ist 0. "
                         f"Bitte Menge angeben oder Position streichen.",
            ))
    return out


# ---------------------------------------------------------------------------
# R1.3 Implausible size
# ---------------------------------------------------------------------------
def r1_3_implausible_size(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        if it.qty in (None, 0):
            continue
        unit = norm_unit(it.unit)
        rng = SANE_QTY_RANGE.get(unit)
        if not rng:
            continue
        lo, hi = rng
        if unit == "psch":
            if it.qty != 1:
                out.append(Risk(
                    rule_id="R1.3", stage=STAGE, oz=it.oz,
                    title="Lump sum with quantity other than 1",
                    reason=f"A lump sum (psch) normally has quantity 1, here {it.qty:g}.",
                    obvious=True, tag="ask",
                    question=f"Pos. {it.oz}: Pauschalposition mit Menge {it.qty:g}. Bitte prüfen.",
                ))
            continue
        if not lo <= it.qty <= hi:
            out.append(Risk(
                rule_id="R1.3", stage=STAGE, oz=it.oz,
                title="Implausible quantity",
                reason=f"{it.qty:g} {it.unit} is outside the usual range ({lo:g}–{hi:g}). "
                       f"Possibly a typo (factor 10 or 1000).",
                obvious=True, tag="ask",
                question=f"Pos. {it.oz} ({it.short_text[:60]}): Menge {it.qty:g} {it.unit} erscheint "
                         f"unplausibel. Bitte bestätigen.",
            ))
    return out


# ---------------------------------------------------------------------------
# R1.4 Duplicate items (within the same section)
# ---------------------------------------------------------------------------
_REPEAT_REF = re.compile(r"wie (vor|position|pos\.?|zuvor)|leistung wie|jedoch|vorbeschrieben|vorgenannt|vorstehend|zuvor beschrieben", re.IGNORECASE)


_PLACEHOLDER = re.compile(r"\[[A-Z]+_\d+\]")   # anonymisation tokens like [PERSON_090]
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _clean(text: str) -> str:
    # Anonymisation tokens like [KENNZEICHEN_007] hide real specs (e.g. a cable type), so two different
    # tokens mean two different things: keep them as words instead of deleting them.
    text = _PLACEHOLDER.sub(lambda m: " " + m.group(0).strip("[]").lower() + " ", text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def _numbers(text: str) -> tuple[str, ...]:
    """All numbers in a text, e.g. DN 80, 50-60 cm, 15-20 cm -> ('80', '50', '60', ...)."""
    return tuple(_NUMBER.findall(_clean(text)))


def r1_4_duplicates(boq: BoQ, long_threshold: float = 0.95) -> list[Risk]:
    """Real duplicates: same section, same unit, same short text, same numbers, near-identical long text.

    Variants that differ only in size (DN 80 vs DN 100) or type (Niederspannung vs Mittelspannung)
    are normal LV practice and are NOT flagged.
    """
    out = []
    by_section: dict[str, list[Item]] = {}
    for it in boq.items:
        by_section.setdefault(it.section, []).append(it)
    for items in by_section.values():
        shorts = [_clean(i.short_text) for i in items]
        longs = [_clean(i.long_text)[:600] for i in items]
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                ia, ib = items[a], items[b]
                if not shorts[a] or shorts[a] != shorts[b]:
                    continue
                if norm_unit(ia.unit) != norm_unit(ib.unit):
                    continue
                # base items vs their alternatives / optional surcharges are meant to look alike
                if {ia.item_type, ib.item_type} & {"optional", "alternative"}:
                    continue
                if re.search(r"\*{2,}\s*(grund|wahl|alternativ|bedarf|eventual)", ia.long_text + ib.long_text, re.I):
                    continue
                # "Leistung wie vor, jedoch ..." items reference each other on purpose
                if _REPEAT_REF.search(ia.short_text):
                    continue
                if _numbers(ia.text) != _numbers(ib.text):
                    continue
                if SequenceMatcher(None, longs[a], longs[b]).ratio() >= long_threshold:
                    out.append(Risk(
                        rule_id="R1.4", stage=STAGE, oz=ib.oz, related_oz=[ia.oz],
                        title="Possible duplicate item",
                        reason=f"Same text and unit as {ia.oz} in the same section. LVs often repeat items for a "
                               f"second area or system, so check: if both are meant, the difference should be stated; "
                               f"if not, pricing both makes your offer too expensive.",
                        probability=0.3, tag="flag",
                        question=f"Pos. {ib.oz} und {ia.oz} sind nahezu identisch beschrieben. "
                                 f"Bitte Abgrenzung erläutern oder eine Position streichen.",
                    ))
    return out


# ---------------------------------------------------------------------------
# R1.5 Numbering problems
# ---------------------------------------------------------------------------
def _oz_key(oz: str):
    parts = re.split(r"[.\s]+", oz.strip("."))
    key = []
    for p in parts:
        m = re.match(r"(\d+)(.*)", p)
        key.append((int(m.group(1)), m.group(2)) if m else (10**9, p))
    return key


def r1_5_numbering(boq: BoQ) -> list[Risk]:
    out = []
    seen: dict[str, int] = {}
    for it in boq.items:
        seen[it.oz] = seen.get(it.oz, 0) + 1
    for oz, n in seen.items():
        if n > 1:
            out.append(Risk(
                rule_id="R1.5", stage=STAGE, oz=oz,
                title="Duplicate position number",
                reason=f"The number {oz} is used {n} times. Questions and prices could be mixed up.",
                obvious=True, tag="ask",
                question=f"Die Ordnungszahl {oz} ist {n}-fach vergeben. Bitte korrigieren.",
            ))
    prev = None
    for it in boq.items:
        k = _oz_key(it.oz)
        if prev is not None and k < prev[1]:
            out.append(Risk(
                rule_id="R1.5", stage=STAGE, oz=it.oz, related_oz=[prev[0]],
                title="Position out of order",
                reason=f"{it.oz} comes after {prev[0]} although its number is lower.",
                tag="flag",
            ))
        prev = (it.oz, k)
    return out


# ---------------------------------------------------------------------------
# R1.6 Arithmetic (only in priced files)
# ---------------------------------------------------------------------------
def r1_6_arithmetic(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        if it.unit_price is None or it.total_price is None or it.qty is None:
            continue
        expected = round(it.qty * it.unit_price, 2)
        if abs(expected - it.total_price) > 0.01:
            out.append(Risk(
                rule_id="R1.6", stage=STAGE, oz=it.oz,
                title="Total doesn't match quantity × unit price",
                reason=f"{it.qty:g} × {it.unit_price:,.2f} = {expected:,.2f}, "
                       f"but the total says {it.total_price:,.2f}.",
                cost_if_happens_eur=abs(expected - it.total_price), probability=1.0,
                obvious=True, tag="ask",
                question=f"Pos. {it.oz}: Der Gesamtbetrag ({it.total_price:,.2f} €) entspricht nicht "
                         f"Menge × Einheitspreis ({expected:,.2f} €). Bitte prüfen und korrigieren.",
            ))
    return out


# ---------------------------------------------------------------------------
# R1.7 Special item types (optional, lump sum)
# ---------------------------------------------------------------------------
def r1_7_special_types(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        is_optional = it.item_type == "optional" or any(k in it.text.lower() for k in OPTIONAL_KEYWORDS)
        if is_optional:
            out.append(Risk(
                rule_id="R1.7", stage=STAGE, oz=it.oz,
                title="Optional item (Bedarfsposition)",
                reason="Only ordered if needed and often not part of the price comparison. "
                       "Price it carefully: it is often ordered anyway.",
                tag="flag",
            ))
        elif it.item_type == "lump_sum":
            out.append(Risk(
                rule_id="R1.7", stage=STAGE, oz=it.oz,
                title="Lump-sum item",
                reason="Fixed price for the whole scope. Check in round 2 whether the scope is clearly limited.",
                tag="flag",
            ))
    return out


# ---------------------------------------------------------------------------
# R1.8 Blanks the bidder must fill in
# ---------------------------------------------------------------------------
def r1_8_open_bidder_blanks(boq: BoQ) -> list[Risk]:
    out = []
    for it in boq.items:
        blanks = [c for c in it.complements if c.kind.lower() == "bidder" and not c.filled]
        if blanks:
            labels = ", ".join(c.label.rstrip(": ") or "?" for c in blanks[:4])
            more = f" (+{len(blanks) - 4} more)" if len(blanks) > 4 else ""
            out.append(Risk(
                rule_id="R1.8", stage=STAGE, oz=it.oz,
                title="Bidder must fill in details",
                reason=f"{len(blanks)} blank(s) to fill in: {labels}{more}. "
                       f"An offer with missing details can be excluded.",
                tag="flag",
            ))
    return out


RULES = [
    r1_1_unit_fits_material,
    r1_2_missing_quantity,
    r1_3_implausible_size,
    r1_4_duplicates,
    r1_5_numbering,
    r1_6_arithmetic,
    r1_7_special_types,
    r1_8_open_bidder_blanks,
]


def run_round1(boq: BoQ) -> list[Risk]:
    findings: list[Risk] = []
    for rule in RULES:
        findings.extend(rule(boq))
    return findings


if __name__ == "__main__":
    import sys
    from collections import Counter

    from core.gaeb_xml import parse_gaeb_xml

    for f in sys.argv[1:]:
        boq = parse_gaeb_xml(f)
        risks = run_round1(boq)
        print(f"== {boq.source_file}: {len(boq.items)} items -> {len(risks)} findings")
        print("   ", dict(Counter(r.rule_id for r in risks)))
        for r in [r for r in risks if r.rule_id not in ("R1.7", "R1.8")][:8]:
            print(f"   {r.rule_id} {r.oz:<14} {r.title} | {r.reason[:110]}")
