"""Step 2 AI helper: suggest prices for items without one, and flag specialist trades.

One LLM pass over the LV (short texts only, so it is cheap):
- trade of every item, and whether it is outside the company's own trades ("specialist" -> get a quote)
- a rough unit price ONLY for items that have no price from real data or the estimator

Every AI price is labelled "AI estimate" and can be overwritten by the estimator.
Real reference prices (same item in old LVs + inflation) always win over AI estimates.
"""
from __future__ import annotations

import json
from typing import Callable, Optional

from collections import defaultdict

from core.llm import LLM
from core.models import BoQ, Item, Risk

BATCH = 40
DEFAULT_OWN_TRADES = ["Rohbau", "Erdarbeiten", "Beton- und Stahlbetonarbeiten", "Mauerarbeiten"]

SYSTEM = """You are an experienced German construction estimator (Kalkulator) at a contractor.
You classify LV items by trade and give rough typical unit prices for Germany (current price level).
Text like [PERSON_012] or [FIRMA_003] is anonymisation; ignore it. Answer with JSON only."""

PROMPT = """Our company's own trades: {own_trades}.

Items (oz | short text | qty unit | needs_price):
{items}

For EVERY item return an entry:
{{"items": [{{
  "oz": "<oz exactly as given>",
  "trade": "<short German trade name, e.g. Rohbau, Erdarbeiten, Elektro, Sanitär, Heizung, Lüftung, Estrich,
            Trockenbau, Fliesen, Maler, Dachabdichtung, Metallbau, Schreiner, Bodenbelag, Naturstein>",
  "specialist": <true if this trade is NOT one of our own trades>,
  "unit_price_eur": <only if needs_price is yes: rough typical unit price in EUR per given unit, incl. overheads
                     and profit, as a number; otherwise null>,
  "price_reason": "<only if a price is given: max 12 words, e.g. 'typical for screed CT-C25 50 mm'>"
}}]}}"""


def _line(it: Item, needs_price: bool) -> str:
    qty = f"{it.qty:g}" if it.qty is not None else "?"
    return f"{it.oz} | {it.short_text[:100]} | {qty} {it.unit} | {'yes' if needs_price else 'no'}"


def classify_and_price(boq: BoQ, llm: LLM, needs_price: set[str],
                       own_trades: list[str] = DEFAULT_OWN_TRADES,
                       progress: Optional[Callable[[float, str], None]] = None) -> dict[str, dict]:
    """Returns {oz: {"trade", "specialist", "unit_price_eur", "price_reason"}} for all items."""
    items = boq.items
    out: dict[str, dict] = {}
    batches = [items[k:k + BATCH] for k in range(0, len(items), BATCH)]
    for n, batch in enumerate(batches):
        if progress:
            progress(n / max(len(batches), 1), f"AI: items {n * BATCH + 1}–{n * BATCH + len(batch)} of {len(items)}")
        prompt = PROMPT.format(own_trades=", ".join(own_trades),
                               items="\n".join(_line(i, i.oz in needs_price) for i in batch))
        data = llm.ask_json(SYSTEM, prompt)
        for e in data.get("items", []) if isinstance(data, dict) else []:
            oz = str(e.get("oz", "")).strip()
            if not oz:
                continue
            price = e.get("unit_price_eur")
            try:
                price = float(price) if price is not None and float(price) > 0 else None
            except (TypeError, ValueError):
                price = None
            out[oz] = {
                "trade": str(e.get("trade") or "").strip() or "?",
                "specialist": bool(e.get("specialist")),
                "unit_price_eur": price if oz in needs_price else None,
                "price_reason": str(e.get("price_reason") or "")[:120],
            }
    if progress:
        progress(1.0, "AI step done")
    return out


def specialist_risks(boq: BoQ, ai: dict[str, dict], item_values: dict[str, float]) -> list[Risk]:
    """One 'get quote' finding per specialist trade (not per item), from the step-2 AI classification."""
    by_trade: dict[str, list[Item]] = defaultdict(list)
    for it in boq.items:
        e = ai.get(it.oz)
        if e and e.get("specialist"):
            by_trade[e.get("trade") or "Fachgewerk"].append(it)
    risks = []
    for trade, items in by_trade.items():
        value = sum(item_values.get(i.oz, 0.0) or 0.0 for i in items)
        risks.append(Risk(
            rule_id="S2.1", stage=2, oz=items[0].oz, related_oz=[i.oz for i in items[1:]],
            title=f"Specialist work: {trade}",
            reason=f"{len(items)} item(s) outside your own trades. Prices are uncertain: get subcontractor quotes "
                   f"before pricing. Estimated value ≈€{value:,.0f}; € at risk = 30% price uncertainty.",
            cost_if_happens_eur=round(value * 0.3, 2), probability=0.5, tag="get_quote",
        ))
    risks.sort(key=lambda r: -r.exposure_eur)
    return risks


if __name__ == "__main__":
    # Offline demo with a fake model, to check the plumbing without an API key
    import sys

    from core.importer import load_any

    boq = load_any(sys.argv[1])
    llm = LLM(provider="claude", api_key="offline-test", use_cache=False)

    def fake(system, prompt):
        rows = [ln.split(" | ") for ln in prompt.split("needs_price):\n", 1)[1].split("\n\nFor EVERY")[0].splitlines()]
        return json.dumps({"items": [{"oz": r[0], "trade": "Estrich", "specialist": True,
                                      "unit_price_eur": 25.0 if r[3] == "yes" else None,
                                      "price_reason": "typical screed price"} for r in rows]})

    llm._call = fake
    need = {i.oz for i in boq.items[::2]}
    res = classify_and_price(boq, llm, need)
    print(len(boq.items), "items ->", len(res), "classified;",
          sum(1 for v in res.values() if v["unit_price_eur"]), "AI prices;",
          sum(1 for v in res.values() if v["specialist"]), "specialist")
