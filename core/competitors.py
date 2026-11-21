"""Approved bidder assumptions and deterministic tender-history summaries.

All editable percentages are percentage units (2.5 means 2.5%).
"""
import csv
import io
import math
from collections import defaultdict
from statistics import median

COLUMNS = ("name", "region", "value_from", "value_below", "building_type", "trade",
           "material", "min_share_pct", "markup_shift_pp", "market_gap_pct", "markup_sd_pp",
           "bid_probability_pct", "evidence")
TEXT = {"name", "region", "building_type", "trade", "material", "evidence"}
MATERIALS = ("Holz", "Beton", "Stahl", "Glas", "Ziegel")


def validate(rows):
    cleaned = []
    for idx, raw in enumerate(rows, 1):
        if not isinstance(raw, dict) or set(raw) - set(COLUMNS):
            raise ValueError(f"Row {idx}: unexpected rule fields.")
        row = {}
        for key in COLUMNS:
            v = raw.get(key)
            if v is None or isinstance(v, float) and math.isnan(v):
                v = ""
            if key in TEXT:
                row[key] = str(v).strip()
            elif str(v).strip():
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError(f"Row {idx}: invalid {key}.")
                row[key] = v
            else:
                row[key] = None
        if not row["name"]:
            raise ValueError(f"Row {idx}: enter a bidder name.")
        for key in ("min_share_pct", "bid_probability_pct", "markup_sd_pp"):
            if row[key] is not None and not 0 <= row[key] <= 100:
                raise ValueError(f"Row {idx}: {key} must be 0–100.")
        if row["market_gap_pct"] is not None and row["market_gap_pct"] <= -100:
            raise ValueError("Market gap must exceed −100%.")
        if row["min_share_pct"] is not None and not row["material"]:
            raise ValueError("Select a material for the share condition.")
        if row["material"] and row["material"].capitalize() not in MATERIALS:
            raise ValueError(f"Materials: {', '.join(MATERIALS)}")
        if row["value_from"] is not None and row["value_below"] is not None and row["value_from"] >= row["value_below"]:
            raise ValueError("Minimum project value must be below the upper limit.")
        cleaned.append(row)
    return cleaned


def features(boq, value, region, building):
    items = boq.items
    return dict(value=value, region=region.strip().casefold(), building_type=building.strip().casefold(),
                trades={t.strip().casefold() for i in items for t in i.section_path},
                shares={m.casefold(): 100 * sum(m.casefold() in i.text.casefold() for i in items)
                        / max(1, len(items)) for m in MATERIALS})


def resolve(rows, project, selected, mean, sd):
    bidders = []
    for name in selected:
        shift, gap, spread, probability = 0., 0., sd, 1.
        for r in rows:
            if r["name"].casefold() != name.casefold():
                continue
            if any(r[k] and r[k].casefold() != project[k] for k in ("region", "building_type")):
                continue
            if r["value_from"] is not None and project["value"] < r["value_from"]:
                continue
            if r["value_below"] is not None and project["value"] >= r["value_below"]:
                continue
            if r["trade"] and r["trade"].casefold() not in project["trades"]:
                continue
            share = project["shares"].get(r["material"].casefold(), 0)
            if r["material"] and (share == 0 or share < (r["min_share_pct"] or 0)):
                continue
            if r["markup_shift_pp"] is not None:
                shift = r["markup_shift_pp"] / 100
            if r["market_gap_pct"] is not None:
                gap = r["market_gap_pct"] / 100
            if r["markup_sd_pp"] is not None:
                spread = r["markup_sd_pp"] / 100
            if r["bid_probability_pct"] is not None:
                probability = r["bid_probability_pct"] / 100
        bidders.append((name, mean + shift, spread, probability, gap))
    return bidders


def history_rules(source):
    # Each tender has its own benchmark so differently sized contracts can be compared.
    reader = csv.DictReader(io.StringIO(source.strip().lstrip("\ufeff")))
    required = {"tender", "region", "bidder", "bid_eur", "winner"}
    if not required <= set(reader.fieldnames or []):
        raise ValueError("Required CSV columns: tender,region,bidder,bid_eur,winner")
    tenders = defaultdict(dict)
    for line, row in enumerate(reader, 2):
        tender, region, name, amount, winner = [(row.get(k) or "").strip() for k in
                                                ("tender", "region", "bidder", "bid_eur", "winner")]
        price = float(amount)
        if not all((tender, region, name)) or not math.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid name, region or price on line {line}.")
        if winner.lower() not in ("yes", "no", ""):
            raise ValueError(f"Use yes, no or blank for winner on line {line}.")
        bids = tenders[tender.casefold()]
        if name.casefold() in bids or any(b[0].casefold() != region.casefold() for b in bids.values()):
            raise ValueError(f"Duplicate bidder or inconsistent region on line {line}.")
        bids[name.casefold()] = (region, name, price, winner.lower() == "yes")
    grouped = defaultdict(list)
    for tender, bids in tenders.items():
        if sum(b[3] for b in bids.values()) > 1:
            raise ValueError(f"Multiple winners for {tender}. Use one tender ID per lot.")
        benchmark = median(b[2] for b in bids.values())
        for region, name, price, won in bids.values():
            grouped[name.casefold(), region.casefold()].append(
                (name, region, 100 * (price / benchmark - 1) if len(bids) >= 2 else None, won))
    result = []
    for entries in grouped.values():
        name, region = entries[0][:2]
        gaps = [e[2] for e in entries if e[2] is not None]
        result.append(dict(name=name, region=region, market_gap_pct=round(median(gaps), 3) if gaps else None,
                           evidence=f"{len(entries)} recorded bids; {sum(e[3] for e in entries)} confirmed wins; "
                                    f"{len(gaps)} comparable tender medians."))
    if not result:
        raise ValueError("Add at least one bid.")
    return validate(result)
