"""Planted-error test: each rule must fire on an LV where we removed/broke something on purpose."""
from core.models import BoQ, Item, Note
from core.prices import PriceBook
from core.rules_round2 import run_round2


def _item(oz, short, qty, unit, long="", typ="normal"):
    return Item(oz=oz, short_text=short, long_text=long, qty=qty, unit=unit, section_path=["Test"], item_type=typ)


def planted_lv() -> BoQ:
    b = BoQ(project="planted", source_file="planted", source_format="test", phase="83")
    b.items = [
        _item("01.0010", "Rohrgrabenaushub bis 2 m Tiefe", 800, "m3"),                    # no backfill/disposal, no soil
        _item("02.0010", "Druckrohr PE100 Trinkwasser verlegen", 300, "m"),               # no size, no pressure test
        _item("03.0010", "Ortbeton Bodenplatte herstellen", 120, "m3"),                    # no formwork, no class
        _item("04.0010", "Stahlbeton Wand herstellen C30/37", 60, "m3"),                  # class contradicts notes, no rebar
        _item("05.0010", "Verkehrssicherung", 1, "psch", "Alle erforderlichen Maßnahmen", "lump_sum"),
    ]
    b.notes = [Note([], "Für alle Betonbauteile gilt C25/30.")]                           # no site setup anywhere
    return b


def test_rules_fire():
    risks = run_round2(planted_lv(), PriceBook(), check_site_setup=True)
    titles = {r.title for r in risks}
    for expected in [
        "Excavation without backfill or disposal",
        "Water pipe without pressure test",
        "Drinking-water pipe without flushing / disinfection",
        "Concrete without formwork",
        "Reinforced concrete without rebar",
        "Missing: Site setup (Baustelleneinrichtung)",
        "Soil not described (no Homogenbereich / soil class)",
        "Pipe without size",
        "Open-ended lump sum",
        "Item contradicts notes (concrete class)",
    ]:
        assert expected in titles, f"missing finding: {expected}"
    assert sum(r.exposure_eur for r in risks) > 0


def test_site_setup_requires_project_scope():
    boq = planted_lv()
    assert not any(r.rule_id == "R2.2" for r in run_round2(boq, PriceBook()))
    boq.notes.append(Note([], "Baustelleneinrichtung ist in einem anderen Los enthalten."))
    assert not any(r.rule_id == "R2.2" for r in run_round2(boq, PriceBook(), check_site_setup=True))


if __name__ == "__main__":
    risks = run_round2(planted_lv(), PriceBook(), check_site_setup=True)
    for r in risks:
        print(f"{r.rule_id} {str(r.oz):<8} €{r.exposure_eur:>8,.0f}  {r.title}")
    print(f"total € at risk: {sum(r.exposure_eur for r in risks):,.0f}")
    test_rules_fire()
    print("all planted errors found")
