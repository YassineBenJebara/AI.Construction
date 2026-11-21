"""Triage: focus on the items that carry most of the money ("don't scan everything").

value = quantity × reference unit price. Items making up ~80 % of the known value are the focus;
items without any price estimate are kept separately, because an unknown price is itself a risk.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.models import BoQ, Item
from core.prices import PriceBook


@dataclass
class ItemValue:
    item: Item
    unit_price: float | None
    value: float | None
    source: str
    confidence: float


def value_items(boq: BoQ, book: PriceBook) -> list[ItemValue]:
    out = []
    for it in boq.items:
        price, src, conf = book.estimate(it)
        value = round((it.qty or 0) * price, 2) if price is not None and it.qty else None
        out.append(ItemValue(it, price, value, src, conf))
    return out


def triage(boq: BoQ, book: PriceBook, share: float = 0.8) -> dict:
    """Returns focus items (top share of value), unpriced items, and the rest, plus totals."""
    values = value_items(boq, book)
    priced = sorted([v for v in values if v.value], key=lambda v: -v.value)
    unpriced = [v for v in values if not v.value and v.item.item_type != "optional"]
    total = sum(v.value for v in priced)
    focus, running = [], 0.0
    for v in priced:
        if running >= share * total:
            break
        focus.append(v)
        running += v.value
    rest = priced[len(focus):]
    return {
        "focus": focus,
        "unpriced": unpriced,
        "rest": rest,
        "total_value": round(total, 2),
        "focus_value": round(running, 2),
        "values_by_oz": {v.item.oz: v for v in values},
    }
