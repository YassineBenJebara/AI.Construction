"""Round 3 – what rules can't see, using an LLM (Claude or a local model).

Two checks:
1. Item review (batches of items): unclear wording, contradictions with the notes, missing information,
   trade classification (specialist work = outside the company's own trades), rough unit price estimate.
2. Missing items per trade: "what would an experienced estimator expect here that isn't in the LV?"

The LLM only finds and explains. € values stay plain math on top of its findings, and every AI-based
number is labelled as such. The estimator approves every finding, as in the other rounds.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Callable, Optional

from core.llm import LLM
from core.models import BoQ, Item, Risk

STAGE = 3
BATCH = 25
DEFAULT_OWN_TRADES = ["Rohbau", "Erdarbeiten", "Beton- und Stahlbetonarbeiten", "Mauerarbeiten"]

SYSTEM_REVIEW = """You are an experienced German construction estimator (Kalkulator) at a contractor.
You review a received LV (Leistungsverzeichnis) before bidding. Be precise and conservative:
most items are fine. Only report an issue if it could really change the price, cause a dispute,
or a change order (Nachtrag). Standard VOB/STLB wording is not an issue.
Text like [PERSON_012] or [FIRMA_003] is anonymisation: never report it as an issue.
Answer with JSON only, no prose."""

PROMPT_REVIEW = """Our company's own trades: {own_trades}.
Preliminary notes of this LV (excerpt):
<<<
{notes}
>>>

Items:
{items}

For EVERY item return an entry. JSON format:
{{"items": [{{
  "oz": "<oz exactly as given>",
  "trade": "<short German trade name, e.g. Rohbau, Elektro, Sanitär, Estrich, Trockenbau, Dachabdichtung>",
  "specialist": <true if this trade is NOT one of our own trades>,
  "unit_price_eur": <rough typical unit price in EUR for this item in Germany, number, or null if unknown>,
  "issues": [{{
     "type": "vague" | "contradiction" | "missing_info",
     "explanation": "<one short English sentence: what is unclear and why it matters for the price>",
     "question_de": "<ready-to-send German question to the client (Bieterfrage), citing the OZ>"
  }}]
}}]}}
"issues" is usually an empty list."""

SYSTEM_MISSING = """You are an experienced German construction estimator (Kalkulator) at a contractor.
You check whether an LV for one trade is complete. Be conservative: only list work that is really
needed for this trade, is clearly missing, and is not plausibly covered by another item or by one of
the project's other LVs (trades). Text like [PERSON_012] is anonymisation. Answer with JSON only."""

PROMPT_MISSING = """Project trades (each has its own LV): {trades}

Trade to check: {trade}
Its items (OZ | short text | qty unit):
{items}

List at most 5 missing items. JSON format:
{{"missing": [{{
  "item": "<German name of the missing work>",
  "explanation": "<one short English sentence why it is needed and missing>",
  "question_de": "<ready-to-send German question to the client>",
  "confidence": <0.0-1.0 how sure you are it is really missing>,
  "cost_low_eur": <rough low cost estimate for this project, number>,
  "cost_high_eur": <rough high cost estimate, number>
}}]}}
Return {{"missing": []}} if nothing is clearly missing."""


def _item_line(it: Item) -> str:
    long = it.long_text.replace("\n", " ")
    if len(long) > 600:
        long = long[:600] + " …"
    return json.dumps({"oz": it.oz, "short": it.short_text, "long": long, "qty": it.qty, "unit": it.unit,
                       "section": it.section}, ensure_ascii=False)


def _notes_for(boq: BoQ, items: list[Item], limit: int = 2500) -> str:
    trades = {i.section_path[0] for i in items if i.section_path}
    texts = [n.text for n in boq.notes if not n.section_path or n.section_path[0] in trades]
    joined = "\n---\n".join(texts)
    return joined[:limit] if joined else "(none)"


def review_items(boq: BoQ, llm: LLM, own_trades: list[str] = DEFAULT_OWN_TRADES,
                 progress: Optional[Callable[[float, str], None]] = None) -> dict[str, dict]:
    """LLM review of all items in batches. Returns {oz: entry} with trade, specialist, price, issues."""
    items = [i for i in boq.items]
    results: dict[str, dict] = {}
    batches = [items[k:k + BATCH] for k in range(0, len(items), BATCH)]
    for n, batch in enumerate(batches):
        if progress:
            progress(n / max(len(batches), 1), f"AI review: items {n * BATCH + 1}–{n * BATCH + len(batch)} of {len(items)}")
        prompt = PROMPT_REVIEW.format(own_trades=", ".join(own_trades), notes=_notes_for(boq, batch),
                                      items="\n".join(_item_line(i) for i in batch))
        data = llm.ask_json(SYSTEM_REVIEW, prompt)
        for entry in data.get("items", []) if isinstance(data, dict) else []:
            oz = str(entry.get("oz", "")).strip()
            if oz:
                results[oz] = entry
    if progress:
        progress(1.0, "AI review done")
    return results


def find_missing(boq: BoQ, llm: LLM, progress: Optional[Callable[[float, str], None]] = None) -> dict[str, list[dict]]:
    """Per trade: items an experienced estimator would expect but the LV doesn't contain."""
    by_trade: dict[str, list[Item]] = defaultdict(list)
    for it in boq.items:
        by_trade[it.section_path[0] if it.section_path else "LV"].append(it)
    trades = list(by_trade)
    out: dict[str, list[dict]] = {}
    for n, (trade, items) in enumerate(by_trade.items()):
        if progress:
            progress(n / max(len(trades), 1), f"Completeness check: {trade}")
        lines = "\n".join(f"{i.oz} | {i.short_text[:90]} | {i.qty if i.qty is not None else '?'} {i.unit}"
                          for i in items[:200])
        data = llm.ask_json(SYSTEM_MISSING, PROMPT_MISSING.format(trades=", ".join(trades), trade=trade, items=lines))
        out[trade] = data.get("missing", []) if isinstance(data, dict) else []
    if progress:
        progress(1.0, "Completeness check done")
    return out


def to_risks(boq: BoQ, review: dict[str, dict], missing: dict[str, list[dict]],
             item_values: dict[str, float]) -> list[Risk]:
    """Turn LLM findings into Risks with € values (plain math on top of the findings).

    item_values: {oz: estimated item value in €} from the PriceBook or the AI price estimate.
    """
    risks: list[Risk] = []
    share = {"vague": (0.15, 0.3, "Unclear description"),
             "contradiction": (0.10, 0.5, "Contradiction in the LV"),
             "missing_info": (0.15, 0.3, "Missing information")}
    for it in boq.items:
        entry = review.get(it.oz)
        if not entry:
            continue
        value = item_values.get(it.oz, 0.0) or 0.0
        for issue in entry.get("issues", []) or []:
            typ = issue.get("type", "vague")
            cost_share, prob, title = share.get(typ, share["vague"])
            risks.append(Risk(
                rule_id="R3.1", stage=STAGE, oz=it.oz, title=title,
                reason=f"{issue.get('explanation', '')} (AI finding; € = {cost_share:.0%} of item value "
                       f"≈€{value:,.0f})",
                cost_if_happens_eur=round(value * cost_share, 2), probability=prob,
                obvious=(typ == "contradiction"), tag="ask", question=issue.get("question_de", ""),
            ))

    # Specialist work: one finding per trade, not per item
    spec: dict[str, list[Item]] = defaultdict(list)
    for it in boq.items:
        entry = review.get(it.oz)
        if entry and entry.get("specialist"):
            spec[entry.get("trade") or "Fachgewerk"].append(it)
    for trade, items in spec.items():
        value = sum(item_values.get(i.oz, 0.0) or 0.0 for i in items)
        risks.append(Risk(
            rule_id="R3.2", stage=STAGE, oz=items[0].oz, related_oz=[i.oz for i in items[1:]],
            title=f"Specialist work: {trade}",
            reason=f"{len(items)} item(s) outside your own trades. High price uncertainty: get subcontractor "
                   f"quotes before pricing. Estimated value ≈€{value:,.0f}; € at risk = 30% uncertainty.",
            cost_if_happens_eur=round(value * 0.3, 2), probability=0.5, tag="get_quote",
        ))

    # Missing items per trade (AI cost estimate, clearly labelled)
    for trade, items in missing.items():
        for m in items:
            low = float(m.get("cost_low_eur") or 0)
            high = float(m.get("cost_high_eur") or low)
            mid = (low + high) / 2
            conf = float(m.get("confidence") or 0.5)
            risks.append(Risk(
                rule_id="R3.3", stage=STAGE, oz=None, title=f"Possibly missing ({trade}): {m.get('item', '?')}",
                reason=f"{m.get('explanation', '')} AI cost estimate €{low:,.0f}–{high:,.0f}, "
                       f"AI confidence {conf:.0%}.",
                cost_if_happens_eur=round(mid, 2), probability=round(min(conf, 1.0) * 0.8, 2),
                tag="ask", question=m.get("question_de", ""),
            ))
    risks.sort(key=lambda r: -r.exposure_eur)
    return risks


def ai_unit_prices(review: dict[str, dict]) -> dict[str, float]:
    """Rough unit prices suggested by the AI, {oz: €/unit}, used only where no real reference exists."""
    out = {}
    for oz, entry in review.items():
        p = entry.get("unit_price_eur")
        try:
            if p is not None and float(p) > 0:
                out[oz] = float(p)
        except (TypeError, ValueError):
            continue
    return out
