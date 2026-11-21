"""Round 2 – completeness and consistency (plain code + lookup tables), with € values.

€ exposure = probability × cost if it happens.
Costs use the PriceBook (real awarded prices where possible, placeholders otherwise).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.lookups import norm_unit
from core.models import BoQ, Item, Risk
from core.prices import PriceBook

STAGE = 2


def _low(s: str) -> str:
    return (s or "").lower()


def _lv_text(boq: BoQ) -> str:
    """All item texts and notes of the LV in one lower-case string, for 'is X anywhere?' checks."""
    parts = [i.text for i in boq.items] + [n.text for n in boq.notes]
    return _low("\n".join(parts))


def _is_surcharge(it: Item) -> bool:
    return _low(it.short_text).startswith("zulage")


def _head(it: Item) -> str:
    """First word of the short text = what the item IS ('Wandschlitz Beton' is a slot, not concrete)."""
    words = re.findall(r"[a-zäöüß\-]+", _low(it.short_text))
    return words[0].strip("-") if words else ""


# ---------------------------------------------------------------------------
# Lookup tables (extend these to add rules)
# ---------------------------------------------------------------------------
# Concrete that is NOT being cast on site: pipes, precast parts, kerbs, demolition, asphalt
NOT_CAST_CONCRETE = ["rohr", "asphalt", "bordstein", "abbruch", "abbrech", "rückbau", "ausbau", "betonplatten",
                     "stahlbetonplatten", "gehwegplatte",
                     "fertigteil", "vorgefertigt", "pflaster", "schacht", "verrohrung",
                     "bohrung", "kernbohr", "durchbruch", "schneiden", "stemm", "fräsen"]


@dataclass
class CompanionRule:
    name: str                       # shown to the estimator
    trigger: list[str]              # any of these in the item's short text
    partners: list[str]             # any of these anywhere in the LV = OK
    partner_label: str              # human name of the missing work
    price_keyword: str              # PriceBook keyword for the missing work
    partner_unit: str               # unit of the missing work
    factor: float = 1.0             # partner qty = trigger qty × factor (same-unit families only)
    trigger_units: set[str] = field(default_factory=set)  # only use qty if the trigger has one of these units
    lump_cost: float = 0.0          # fallback cost if quantity can't be derived
    probability: float = 0.8
    requires: list[str] = field(default_factory=list)      # LV must mention one of these for the rule to apply
    skip: list[str] = field(default_factory=list)          # trigger item text contains these -> rule not applied
    head_only: bool = False         # trigger must be the item's head word ending (e.g. "...rohr"), not any word


# German names for the missing work, used in the questions to the client
PARTNER_DE = {
    "backfill or soil disposal": "Verfüllung bzw. Bodenabfuhr",
    "pressure test": "Druckprobe",
    "flushing and disinfection": "Spülung und Desinfektion",
    "asphalt restoration": "Wiederherstellung der Asphaltdecke",
    "formwork": "Schalung",
    "rebar": "Bewehrung (Betonstahl)",
}

COMPANIONS: list[CompanionRule] = [
    CompanionRule(
        name="Excavation without backfill or disposal",
        trigger=["aushub"],
        partners=["verfüll", "wiedereinbau", "wieder einbauen", "einbauen", "abfuhr", "abfahren", "entsorg",
                  "abtransport", "laden und", "zwischenlager"],
        partner_label="backfill or soil disposal",
        price_keyword="verfüllung", partner_unit="m3", factor=1.0, trigger_units={"m3"},
        lump_cost=5000.0,
    ),
    CompanionRule(
        name="Water pipe without pressure test",
        head_only=True,
        trigger=["rohr", "leitung"],
        partners=["druckprob", "druckprüf", "dichtheitsprüf"],
        partner_label="pressure test",
        price_keyword="druckprobe", partner_unit="psch", lump_cost=1500.0,
        requires=["trinkwasser", "wasserversorgung", "druckrohr", " wasserleitung", "\nwasserleitung"],
        skip=["schutzrohr", "leerrohr", "kabelschutz", "halter", "demontage", "abbruch", "graben", "aushub",
              "markier", "warnband"],
    ),
    CompanionRule(
        name="Drinking-water pipe without flushing / disinfection",
        head_only=True,
        trigger=["rohr", "leitung"],
        partners=["desinfekt", "spülung", "spülen", "chlorung"],
        partner_label="flushing and disinfection",
        price_keyword="desinfektion", partner_unit="psch", lump_cost=1200.0, probability=0.7,
        requires=["trinkwasser"],
        skip=["schutzrohr", "leerrohr", "kabelschutz", "halter", "demontage", "abbruch", "graben", "aushub",
              "markier", "warnband"],
    ),
    CompanionRule(
        name="Asphalt removed but not restored",
        trigger=["aufbruch", "aufbrechen", "asphalt schneiden", "asphalt abbrechen"],
        partners=["deckschicht", "tragschicht", "asphaltschicht", "asphalt herstellen", "wiederherstell",
                  "oberflächenwiederherstellung"],
        partner_label="asphalt restoration",
        price_keyword="asphalt", partner_unit="m2", factor=1.0, trigger_units={"m2"}, lump_cost=5000.0,
    ),
    CompanionRule(
        name="Concrete without formwork",
        trigger=["ortbeton", "stahlbeton"],
        partners=["schalung"],
        partner_label="formwork",
        price_keyword="schalung", partner_unit="m2", factor=5.0, trigger_units={"m3"}, lump_cost=5000.0,
        skip=["inkl. schalung", "einschl. schalung", "einschließlich schalung"] + NOT_CAST_CONCRETE,
    ),
    CompanionRule(
        name="Reinforced concrete without rebar",
        trigger=["stahlbeton"],
        partners=["betonstahl", "bewehrung", "baustahl"],
        partner_label="rebar",
        price_keyword="betonstahl", partner_unit="t", factor=0.1, trigger_units={"m3"}, lump_cost=5000.0,
        skip=["inkl. bewehrung", "einschl. bewehrung"] + NOT_CAST_CONCRETE,
    ),
]

REQUIRED_ITEMS = [
    # (label, keywords, price keyword, default cost, probability)
    ("Site setup (Baustelleneinrichtung)", ["baustelleneinrichtung", "baustelle einrichten", "einrichten der baustelle"],
     "baustelleneinrichtung", 15000.0, 0.8),
]

SOIL_SPEC = re.compile(r"homogenbereich|bodenklasse|bodengruppe|bodenart|bodenkennwert", re.I)
CONCRETE_CLASS = re.compile(r"\bL?C\s?\d{1,3}\s?/\s?\d{1,3}\b")      # C8/10 … C100/115, LC = lightweight
EXPOSURE_CLASS = re.compile(r"\bX(?:0|[CDFASM]\d)\b")
PIPE_SIZE = re.compile(r"\bDN\s?(?:/\s?OD)?\s?\d+|\bOD\s?\d+|\bd\s?=?\s?\d{2,4}\b|\d{2,4}\s?mm|[øØ]\s?\d+|\bAD\s?\d+|\bDA\s?\d+", re.I)
# "komplett" / "sämtliche" usually mean "complete delivery", not open scope, so they are left out
OPEN_WORDS = ["alle erforderlichen", "nach erfordernis", "nach bedarf", "inkl. aller nebenarbeiten",
              "einschl. aller nebenarbeiten", "nach wahl des an", "alle notwendigen", "nach aufwand"]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def r2_1_companions(boq: BoQ, book: PriceBook) -> list[Risk]:
    out = []
    lv = _lv_text(boq)
    for rule in COMPANIONS:
        if rule.requires and not any(k in lv for k in rule.requires):
            continue
        if any(p in lv for p in rule.partners):
            continue
        triggers = [i for i in boq.items
                    if not _is_surcharge(i)
                    and (any(_head(i).endswith(t) for t in rule.trigger) if rule.head_only
                         else any(t in _low(i.short_text) for t in rule.trigger))
                    and not any(s in _low(i.text) for s in rule.skip)]
        if not triggers:
            continue
        # quantity of the missing work, where units allow
        qty = sum((i.qty or 0) * rule.factor for i in triggers
                  if rule.trigger_units and norm_unit(i.unit) in rule.trigger_units)
        unit_price = book.by_keyword(rule.price_keyword, rule.partner_unit) or 0.0
        if qty > 0 and rule.partner_unit != "psch":
            cost = qty * unit_price
            basis = f"≈{qty:,.0f} {rule.partner_unit} × €{unit_price:,.2f}"
        else:
            cost = unit_price if rule.partner_unit == "psch" and unit_price else rule.lump_cost
            basis = f"lump estimate €{cost:,.0f}"
        ozs = [i.oz for i in triggers]
        out.append(Risk(
            rule_id="R2.1", stage=STAGE, oz=ozs[0], related_oz=ozs[1:],
            title=rule.name,
            reason=f"{len(triggers)} item(s) need {rule.partner_label}, but no item in the LV covers it "
                   f"(e.g. {ozs[0]}: {triggers[0].short_text[:60]}). Cost if you must do it unpaid: {basis}.",
            cost_if_happens_eur=round(cost, 2), probability=rule.probability, obvious=True, tag="ask",
            question=f"Zu Pos. {', '.join(ozs[:3])}{' u.a.' if len(ozs) > 3 else ''}: Im LV ist keine Position für "
                     f"{PARTNER_DE.get(rule.partner_label, rule.partner_label)} enthalten. Ist diese Leistung in "
                     f"anderen Positionen einzurechnen, in einem anderen Los enthalten, oder wird sie nachträglich beauftragt?",
        ))
    return out


def r2_2_required_items(
    boq: BoQ, book: PriceBook, *, check_site_setup: bool = False
) -> list[Risk]:
    if not check_site_setup or not boq.items:
        return []
    out = []
    lv = _lv_text(boq)
    for label, keywords, price_kw, default, prob in REQUIRED_ITEMS:
        if any(k in lv for k in keywords):
            continue
        cost = book.by_keyword(price_kw, "psch") or default
        out.append(Risk(
            rule_id="R2.2", stage=STAGE, oz=None, title=f"Missing: {label}",
            reason=f"Project-wide site setup is in the review scope, but the LV items and notes do not "
                   f"mention it. Check where to include the cost. Estimated cost €{cost:,.0f}.",
            cost_if_happens_eur=cost, probability=prob, obvious=True, tag="ask",
            question="Wo ist die projektweite Baustelleneinrichtung einzukalkulieren? "
                     "Ist sie bereits in einem anderen Los enthalten?",
        ))
    return out


def r2_3_missing_specs(boq: BoQ, book: PriceBook) -> list[Risk]:
    out = []
    notes = _low("\n".join(n.text for n in boq.notes))
    lv = _lv_text(boq)

    # Soil description: often defined once in the notes, so check the whole LV
    excavation = [i for i in boq.items if "aushub" in _low(i.short_text) and not _is_surcharge(i)]
    if excavation and not SOIL_SPEC.search(lv):
        vol = sum(i.qty or 0 for i in excavation if norm_unit(i.unit) == "m3")
        extra = vol * (60.0 - 15.0)  # rock/difficult soil vs normal soil, placeholder prices
        out.append(Risk(
            rule_id="R2.3", stage=STAGE, oz=excavation[0].oz, related_oz=[i.oz for i in excavation[1:]],
            title="Soil not described (no Homogenbereich / soil class)",
            reason=f"{len(excavation)} excavation item(s), {vol:,.0f} m³, but the LV never describes the soil. "
                   f"Harder soil than assumed could cost ≈€{extra:,.0f} more.",
            cost_if_happens_eur=round(extra, 2), probability=0.2, obvious=True, tag="ask",
            question="Für die Erdarbeiten fehlt die Angabe der Homogenbereiche bzw. Bodenklassen. "
                     "Bitte Baugrundgutachten oder Homogenbereiche gemäß DIN 18300 nachreichen.",
        ))

    # Concrete strength class, per item (notes may define it for all)
    notes_raw = "\n".join(n.text for n in boq.notes)   # regexes are case-sensitive (C25/30, XC4)
    notes_has_class = bool(CONCRETE_CLASS.search(notes_raw))
    for it in boq.items:
        if _head(it).endswith("beton") and not _is_surcharge(it):
            if any(k in _low(it.text) for k in NOT_CAST_CONCRETE) or CONCRETE_CLASS.search(it.text) or notes_has_class:
                continue
            price, _, _ = book.estimate(it)
            cost = (it.qty or 0) * (price or 200.0) * 0.15  # higher class ≈ +15 %
            out.append(Risk(
                rule_id="R2.3", stage=STAGE, oz=it.oz, title="Concrete without strength class",
                reason=f"No class like C25/30 given. A higher class than assumed costs ≈€{cost:,.0f} more.",
                cost_if_happens_eur=round(cost, 2), probability=0.4, tag="ask",
                question=f"Pos. {it.oz}: Bitte Betonfestigkeitsklasse und Expositionsklasse angeben.",
            ))

    # Pipe size, per item
    for it in boq.items:
        head = re.findall(r"[a-zäöüß\-]+", _low(it.short_text))
        if not head or _is_surcharge(it):
            continue
        is_pipe = head[0].strip("-").endswith("rohr") or head[0].startswith("rohrleitung")
        if any(k in _low(it.short_text) for k in ("markier", "warnband", "ortung", "trassenband", "schild",
                                                   "schutzrohr", "leerrohr")) or "passend zu" in _low(it.text):
            is_pipe = False  # marking tape and signs follow the pipe; they have no diameter of their own
        if is_pipe and norm_unit(it.unit) == "m" and not PIPE_SIZE.search(it.text):
            price, _, _ = book.estimate(it)
            cost = (it.qty or 0) * (price or 50.0) * 0.3
            out.append(Risk(
                rule_id="R2.3", stage=STAGE, oz=it.oz, title="Pipe without size",
                reason="No diameter (DN, mm) given, so the price can't be calculated reliably.",
                cost_if_happens_eur=round(cost, 2), probability=0.5, obvious=True, tag="ask",
                question=f"Pos. {it.oz}: Bitte Nennweite / Durchmesser der Leitung angeben.",
            ))
    return out


def r2_5_open_lump_sums(boq: BoQ, book: PriceBook) -> list[Risk]:
    out = []
    for it in boq.items:
        if it.item_type != "lump_sum" and norm_unit(it.unit) != "psch":
            continue
        words = [w for w in OPEN_WORDS if w in _low(it.text)]
        if not words:
            continue
        price, src, _ = book.estimate(it)
        base = price or 5000.0
        cost = base * 0.3
        out.append(Risk(
            rule_id="R2.5", stage=STAGE, oz=it.oz, title="Open-ended lump sum",
            reason=f"Fixed price, but the scope is open (\"{words[0]}\"). Unknown extra work is at your cost. "
                   f"Estimated uncertainty 30% of ≈€{base:,.0f}"
                   f"{' (' + src + ')' if src else ' (placeholder)'}.",
            cost_if_happens_eur=round(cost, 2), probability=0.5, tag="ask",
            question=f"Pos. {it.oz} ({it.short_text[:50]}): Pauschale mit offenem Leistungsumfang "
                     f"(\"{words[0]}\"). Bitte den Umfang abschließend beschreiben oder Mengen angeben.",
        ))
    return out


def r2_6_optional_share(boq: BoQ, book: PriceBook) -> list[Risk]:
    if not boq.items:
        return []
    opt = [i for i in boq.items if i.item_type == "optional"]
    share = len(opt) / len(boq.items)
    if share <= 0.10:
        return []
    return [Risk(
        rule_id="R2.6", stage=STAGE, oz=None, title="Many optional items",
        reason=f"{len(opt)} of {len(boq.items)} items ({share:.0%}) are optional. The scope is unclear, "
               f"and optional items are often ordered anyway.",
        tag="flag",
    )]


def r2_7_notes_vs_items(boq: BoQ, book: PriceBook) -> list[Risk]:
    """Concrete / exposure classes in the notes that differ from those in items."""
    out = []
    notes = "\n".join(n.text for n in boq.notes)
    for pattern, label in ((CONCRETE_CLASS, "concrete class"), (EXPOSURE_CLASS, "exposure class")):
        note_classes = {re.sub(r"\s", "", m) for m in pattern.findall(notes)}
        if not note_classes:
            continue
        for it in boq.items:
            item_classes = {re.sub(r"\s", "", m) for m in pattern.findall(it.text)}
            diff = item_classes - note_classes
            if item_classes and diff:
                out.append(Risk(
                    rule_id="R2.7", stage=STAGE, oz=it.oz, title=f"Item contradicts notes ({label})",
                    reason=f"The notes say {', '.join(sorted(note_classes))}, this item says "
                           f"{', '.join(sorted(item_classes))}. Which one counts?",
                    cost_if_happens_eur=round((it.qty or 0) * ((book.estimate(it)[0]) or 200.0) * 0.10, 2),
                    probability=0.5, obvious=True, tag="ask",
                    question=f"Pos. {it.oz}: Die Vorbemerkungen nennen {', '.join(sorted(note_classes))}, "
                             f"die Position {', '.join(sorted(item_classes))}. Welche Angabe gilt?",
                ))
    return out


INCLUDE_WORDS = ["einzurechnen", "einzukalkulieren", "im einheitspreis enthalten"]


def r2_8_included_extras(boq: BoQ, book: PriceBook) -> list[Risk]:
    """The LV says extra work is to be included in the price ('sind einzurechnen'): add a markup.

    Asking is pointless here (the LV already answers it), so the action is price_in.
    """
    out = []
    for it in boq.items:
        low = _low(it.text)
        word = next((w for w in INCLUDE_WORDS if w in low), None)
        if not word or _is_surcharge(it):
            continue
        price, src, _ = book.estimate(it)
        value = (it.qty or 1) * (price or 0.0)
        if value <= 0:
            continue
        cost = value * 0.2
        out.append(Risk(
            rule_id="R2.8", stage=STAGE, oz=it.oz, title="Extra work to include in your price",
            reason=f"The LV says the extra effort is part of this item (\"{word}\"), so it can't be claimed later. "
                   f"Cover it with a markup: 20% of the item value ≈€{value:,.0f}.",
            cost_if_happens_eur=round(cost, 2), probability=0.8, tag="price_in",
        ))
    return out


RULES = [r2_1_companions, r2_3_missing_specs, r2_5_open_lump_sums,
         r2_6_optional_share, r2_7_notes_vs_items, r2_8_included_extras]


def run_round2(
    boq: BoQ, book: PriceBook, *, check_site_setup: bool = False
) -> list[Risk]:
    findings: list[Risk] = []
    for rule in RULES:
        findings.extend(rule(boq, book))
    findings.extend(r2_2_required_items(boq, book, check_site_setup=check_site_setup))
    findings.sort(key=lambda r: -r.exposure_eur)
    return findings


if __name__ == "__main__":
    import sys

    from core.gaeb_xml import parse_gaeb_xml

    book = PriceBook.from_folder(sys.argv[1])
    for f in sys.argv[2:]:
        boq = parse_gaeb_xml(f)
        risks = run_round2(boq, book)
        total = sum(r.exposure_eur for r in risks)
        print(f"== {boq.source_file}: {len(risks)} findings, € at risk ≈ {total:,.0f}")
        for r in risks[:10]:
            print(f"   {r.rule_id} {str(r.oz):<12} €{r.exposure_eur:>9,.0f}  {r.title} | {r.reason[:95]}")
