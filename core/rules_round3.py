"""Round 3 – what rules can't see, using an LLM (Claude or a local model).

Two checks:
1. Item review (batches of items): unclear wording, contradictions with the notes, missing information.
2. Missing items per trade: "what would an experienced estimator expect here that isn't in the LV?"
Trades, specialist work and missing prices are handled once in step 2 (core/ai_prices.py), not here.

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

PROMPT_REVIEW = """Preliminary notes of this LV (excerpt):
<<<
{notes}
>>>

Items:
{items}

Return ONLY items that have at least one issue. For each issue, also suggest what the contractor should do:
- "ask": the gap is obvious, or the price cannot be set without the client's answer (Bieterfrage).
  Obvious gaps must be asked, otherwise the contractor can lose the right to claim extra payment later.
- "price_in": the uncertainty is small or predictable; the contractor covers it with a markup on the item.
- "document": it depends on something that has not happened yet (site conditions, dates, other trades);
  the contractor records an assumption in his calculation.
If the LV says the information is only given after the award ("nach Auftragserteilung", "wird gesondert
mitgeteilt"), prefer "document": asking will not get an answer. If the LV says the extra work is to be
included in the price ("sind einzurechnen"), prefer "price_in". If unsure, use "ask".

JSON format:
{{"items": [{{
  "oz": "<oz exactly as given>",
  "issues": [{{
     "type": "vague" | "contradiction" | "missing_info",
     "explanation": "<one short English sentence: what is unclear and why it matters for the price>",
     "suggested_tag": "ask" | "price_in" | "document",
     "question_de": "<if ask: ready-to-send German question to the client, citing the OZ; else empty>",
     "assumption_de": "<if document: German assumption for the calculation, e.g. 'Preis gilt unter der Annahme: kein Grundwasser bis Baugrubensohle'; else empty>",
     "markup_reason": "<if price_in: one short English sentence what the markup covers; else empty>"
  }}]
}}]}}
Most items have no issue: return {{"items": []}} if none do."""

SYSTEM_MISSING = """You are an experienced German construction estimator (Kalkulator) at a contractor.
You check whether an LV for one trade is complete. Be conservative.
Rules:
- Only list work that is a mandatory companion of an item that IS in this LV
  (example: formwork for cast concrete, backfill for excavation) and that no item in the project covers.
- Never infer work from a different building element. Example: perimeter insulation (Perimeterdämmung)
  below ground does NOT mean render (Putz) is missing; render belongs to façade or interior finishing.
- Every finding must name the OZ of the item that makes the work necessary ("triggered_by_oz").
  If you cannot name one, do not report it.
- Do not report work that plausibly belongs to another trade's LV in this project.
- Text like [PERSON_012] is anonymisation; ignore it. Answer with JSON only."""

PROMPT_MISSING = """Project trades (each has its own LV): {trades}

Trade to check: {trade}
Its items (OZ | short text | qty unit):
{items}

List at most 5 missing items. JSON format:
{{"missing": [{{
  "item": "<German name of the missing work>",
  "triggered_by_oz": "<OZ of the item in the list above that makes this work necessary>",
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
    """LLM review of all items in batches. Returns {oz: entry} with the issues the model found."""
    items = [i for i in boq.items]
    results: dict[str, dict] = {}
    batches = [items[k:k + BATCH] for k in range(0, len(items), BATCH)]
    for n, batch in enumerate(batches):
        if progress:
            progress(n / max(len(batches), 1), f"AI review: items {n * BATCH + 1}–{n * BATCH + len(batch)} of {len(items)}")
        prompt = PROMPT_REVIEW.format(notes=_notes_for(boq, batch),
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
    """Per trade: items an experienced estimator would expect but the LV doesn't contain.

    The model must name the item that triggers the need (triggered_by_oz). Findings without a valid
    trigger, with low confidence, or whose work already appears somewhere in the project are dropped.
    """
    by_trade: dict[str, list[Item]] = defaultdict(list)
    for it in boq.items:
        by_trade[it.section_path[0] if it.section_path else "LV"].append(it)
    trades = list(by_trade)
    project_text = " ".join(i.short_text.lower() for i in boq.items)
    out: dict[str, list[dict]] = {}
    for n, (trade, items) in enumerate(by_trade.items()):
        if progress:
            progress(n / max(len(trades), 1), f"Completeness check: {trade}")
        lines = "\n".join(f"{i.oz} | {i.short_text[:90]} | {i.qty if i.qty is not None else '?'} {i.unit}"
                          for i in items[:200])
        data = llm.ask_json(SYSTEM_MISSING, PROMPT_MISSING.format(trades=", ".join(trades), trade=trade, items=lines))
        valid_oz = {i.oz for i in items[:200]}
        kept = []
        for m in (data.get("missing", []) if isinstance(data, dict) else []):
            if str(m.get("triggered_by_oz", "")).strip() not in valid_oz:
                continue                                    # no evidence in the LV: likely an inference
            try:
                if float(m.get("confidence") or 0) < 0.6:
                    continue
            except (TypeError, ValueError):
                continue
            words = [w for w in str(m.get("item", "")).lower().replace("-", " ").split() if len(w) >= 4]
            if words and words[0] in project_text:
                continue                                    # that work already appears somewhere in the project
            kept.append(m)
        out[trade] = kept
    if progress:
        progress(1.0, "Completeness check done")
    return out


# Wording in the LV that decides the action, independent of the AI's choice
DOCUMENT_HINTS = ["nach auftragserteilung", "nach auftrag ", "nach auftrag mitgeteilt", "nach auftrag.",
                  "wird gesondert mitgeteilt", "werden gesondert mitgeteilt", "nach späterer abstimmung",
                  "bestandsaufnahme erfolgt"]          # info only comes after the award: asking won't help
PRICE_IN_HINTS = ["einzurechnen", "einzukalkulieren", "im einheitspreis enthalten", "mit einzurechnen"]
DEFAULT_ASSUMPTION = ("Preis gilt unter der Annahme der im LV beschriebenen Ausführung; Mehraufwand aus "
                      "erst nach Auftragserteilung mitgeteilten Angaben wird als Nachtrag angemeldet.")


def _text_hint(it: Item) -> str:
    """'document' / 'price_in' if the LV wording decides it, else ''."""
    low = f"{it.short_text} {it.long_text}".lower()
    if any(h in low for h in DOCUMENT_HINTS):
        return "document"
    if any(h in low for h in PRICE_IN_HINTS):
        return "price_in"
    return ""


# German first word of an AI "missing" suggestion -> words a rule finding for the same work contains
_SAME_WORK = {
    "schalung": ["formwork", "schalung"],
    "bewehrung": ["rebar", "bewehrung", "betonstahl"],
    "betonstahl": ["rebar", "bewehrung", "betonstahl"],
    "verfüllung": ["backfill", "verfüll"],
    "bodenabfuhr": ["disposal", "abfuhr"],
    "abfuhr": ["disposal", "abfuhr"],
    "druckprobe": ["pressure test", "druckprob"],
    "druckprüfung": ["pressure test", "druckprob"],
    "desinfektion": ["disinfection", "desinfekt"],
    "spülung": ["disinfection", "spülung"],
    "asphalt": ["asphalt"],
    "baustelleneinrichtung": ["site setup", "baustelleneinrichtung"],
}


def _already_found(item_name: str, existing: list[Risk]) -> bool:
    """True if a rule finding (rounds 1/2) already covers the work the AI says is missing."""
    words = [w for w in item_name.lower().replace("-", " ").split() if len(w) >= 4]
    if not words:
        return False
    keys = _SAME_WORK.get(words[0], [words[0]])
    for r in existing:
        if r.status == "dismissed":
            continue
        text = f"{r.title} {r.reason}".lower()
        if any(k in text for k in keys):
            return True
    return False


def to_risks(boq: BoQ, review: dict[str, dict], missing: dict[str, list[dict]],
             item_values: dict[str, float], existing: Optional[list[Risk]] = None) -> list[Risk]:
    """Turn LLM findings into Risks with € values (plain math on top of the findings).

    The AI suggests a tag per issue (ask / price_in / document). Safety rules on top:
    contradictions are always "ask" (obvious gap, keeps the right to claim), unknown or incomplete
    suggestions fall back to "ask". The estimator can change every tag in the table.
    item_values: {oz: estimated item value in €} from the PriceBook (real, own or AI prices).
    existing: findings from rounds 1/2; AI "missing" suggestions they already cover are dropped,
    so the same gap is not counted (and asked) twice.
    """
    risks: list[Risk] = []
    existing = existing or []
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
            tag = str(issue.get("suggested_tag") or "ask").strip().lower()
            question = str(issue.get("question_de") or "").strip()
            assumption = str(issue.get("assumption_de") or "").strip()
            markup = str(issue.get("markup_reason") or "").strip()
            hint = _text_hint(it)
            if hint and typ != "contradiction":
                tag = hint                                   # the LV wording decides (see DOCUMENT/PRICE_IN_HINTS)
                if tag == "document" and not assumption:
                    assumption = DEFAULT_ASSUMPTION
            if typ == "contradiction" or tag not in ("ask", "price_in", "document"):
                tag = "ask"                                  # obvious / unknown: the safe default
            if tag == "document" and not assumption:
                tag = "ask"                                  # no assumption text to record: ask instead
            if tag == "ask" and not question:                # switched to ask without a drafted question
                kind = "widersprüchlichen" if typ == "contradiction" else "unklaren"
                question = (f"Pos. {it.oz}: Bitte klären Sie die {kind} Angaben zu dieser Position "
                            f"({it.short_text[:50]}).")
            reason = f"{issue.get('explanation', '')} (AI finding; € = {cost_share:.0%} of item value ≈€{value:,.0f})"
            if tag == "document":
                reason += f" Assumption for your calculation: «{assumption}»"
            elif tag == "price_in" and markup:
                reason += f" Markup covers: {markup}"
            risks.append(Risk(
                rule_id="R3.1", stage=STAGE, oz=it.oz, title=title, reason=reason,
                cost_if_happens_eur=round(value * cost_share, 2), probability=prob,
                obvious=(typ == "contradiction"), tag=tag,
                question=question if tag == "ask" else "",
            ))

    # Missing items per trade (AI cost estimate, clearly labelled): missing work is asked about
    for trade, items in missing.items():
        for m in items:
            if _already_found(str(m.get("item", "")), existing):
                continue                                    # a rule already found this gap: don't double count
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
