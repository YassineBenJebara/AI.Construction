"""Reference prices: what does an item usually cost?

Sources, in order of priority (first hit wins):
1. A price the estimator typed in for this exact item (override)
2. The company's own price list, imported as CSV (subcontractor quotes, past calculations)
3. Prices from priced past LVs (here: the awarded .D86 / offer files), lifted to today with inflation
4. An AI estimate for items with no real price (step 2 AI button), labelled "AI estimate"
5. A small default table per keyword (placeholders, labelled as such)
Otherwise: no price – the app asks the estimator to enter one.

Note: all these are final unit prices (incl. site overheads, company overheads, risk & profit),
i.e. market prices, not costs. See core/simulation.py for the cost side (Zuschlagskalkulation).
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from typing import Optional

from core.lookups import norm_unit
from core.models import BoQ, Item

# Anonymisation tokens: [PERSON_147], person_0147 and per000115 (the old GAEB files use other styles)
_PLACEHOLDER = re.compile(r"\[[A-Za-z]+_?\d+\]|\b[A-Za-z]+_\d{3,4}\b|\b[A-Za-z]{3}\d{6}\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
DEFAULT_INFLATION = 0.03   # construction price increase per year; check the Destatis Baupreisindex and adjust

# Placeholder prices per keyword in the short text, € per canonical unit. Demo values, not market data.
DEFAULT_PRICES: list[tuple[str, str, float]] = [
    ("baustelleneinrichtung", "psch", 15000.0),
    ("aushub", "m3", 15.0),
    ("verfüllung", "m3", 18.0),
    ("abfuhr", "m3", 30.0),
    ("entsorgung", "m3", 30.0),
    ("entsorgung", "t", 25.0),
    ("druckprobe", "psch", 1500.0),
    ("druckprüfung", "psch", 1500.0),
    ("desinfektion", "psch", 1200.0),
    ("spülung", "psch", 800.0),
    ("asphalt", "m2", 35.0),
    ("verbau", "m2", 25.0),
    ("schalung", "m2", 40.0),
    ("betonstahl", "t", 2000.0),
    ("beton", "m3", 200.0),
    ("abdichtung", "m2", 30.0),
    ("ventil", "St", 450.0),
    ("pumpe", "St", 6000.0),
]


@dataclass
class RefPrice:
    text: str
    unit: str
    unit_price: float
    source: str
    year: int
    anonymised: bool = False      # a word was replaced by a token, so the text is incomplete


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _PLACEHOLDER.sub(" ", text or "").lower()).strip()


def _numbers(text: str) -> set[str]:
    """Numbers in a text, normalised: 'DN 100', '15 cm', '1,5' -> {'100', '15', '1.5'}."""
    return {n.replace(",", ".") for n in _NUMBER.findall(_clean(text))}


def _year_from_name(name: str) -> int:
    """Guess the price year from the file name ('StBALV23040' -> 2023, 'LV24069' -> 2024)."""
    m = re.search(r"(?:^|[^0-9])(20\d{2})(?:[^0-9]|$)", name) or re.search(r"[A-Za-z_](2\d)\d{2,3}", name)
    if m:
        y = int(m.group(1))
        return y if y > 2000 else 2000 + y
    return date.today().year - 1


def _num(s: str) -> Optional[float]:
    s = (s or "").strip().replace("€", "").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:          # 1.234,56 (German) or 1,234.56 (English)
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


class PriceBook:
    def __init__(self, inflation: float = DEFAULT_INFLATION, current_year: Optional[int] = None) -> None:
        self.refs: list[RefPrice] = []          # from priced past LVs
        self.user: list[RefPrice] = []          # from the company's CSV price list
        self.overrides: dict[str, float] = {}   # {oz: €/unit} typed in by the estimator
        self.ai: dict[str, tuple[float, str]] = {}  # {oz: (€/unit, reason)} suggested by the AI, labelled as such
        self.inflation = inflation
        self.current_year = current_year or date.today().year

    # ------------------------------------------------------------------ building
    def add_boq(self, boq: BoQ) -> int:
        """Add every priced item with text from a priced LV. Returns how many were added."""
        year = _year_from_name(boq.source_file)
        n = 0
        for it in boq.items:
            if it.unit_price and it.unit_price > 0 and it.short_text:
                self.refs.append(RefPrice(_clean(it.short_text), norm_unit(it.unit), it.unit_price,
                                          boq.source_file, year, bool(_PLACEHOLDER.search(it.short_text))))
                n += 1
        return n

    @classmethod
    def from_folder(cls, folder: str | Path, **kwargs) -> "PriceBook":
        """Load all priced GAEB files (.D84/.D86/.X84/.X86) in a folder."""
        from core.gaeb90 import parse_gaeb90
        from core.gaeb_xml import parse_gaeb_xml

        book = cls(**kwargs)
        for p in sorted(Path(folder).glob("*")):
            suf = p.suffix.lower()
            try:
                if suf in (".d84", ".d86"):
                    book.add_boq(parse_gaeb90(p))
                elif suf in (".x84", ".x86"):
                    book.add_boq(parse_gaeb_xml(p))
            except Exception:  # a broken file must not stop the app
                continue
        return book

    def load_csv(self, data: bytes | str, source: str = "own price list") -> tuple[int, list[str]]:
        """Import the company's own prices. Columns: text, unit, price (header row optional).

        Accepts ';' or ',' as separator and German or English decimals. Returns (rows added, problems).
        """
        text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
        sample = text[:2000]
        delim = max(";,\t", key=sample.count) if sample.strip() else ";"   # most frequent separator wins
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        added, problems = 0, []
        for n, row in enumerate(rows, 1):
            if len(row) < 3:
                if any(c.strip() for c in row):
                    problems.append(f"row {n}: needs 3 columns (text, unit, price)")
                continue
            price = _num(row[2])
            if price is None:
                if n > 1:  # first row may be a header
                    problems.append(f"row {n}: price '{row[2]}' is not a number")
                continue
            self.user.append(RefPrice(_clean(row[0]), norm_unit(row[1]), price, source, self.current_year))
            added += 1
        return added, problems

    # ------------------------------------------------------------------ lookup
    def _today(self, ref: RefPrice) -> float:
        """Lift an old price to today's level."""
        years = max(self.current_year - ref.year, 0)
        return round(ref.unit_price * (1 + self.inflation) ** years, 2)

    def _best(self, refs: list[RefPrice], text: str, unit: str, min_score: float):
        """Best reference with the same unit, similar text and the SAME numbers (DN 100 ≠ DN 150)."""
        t, u = _clean(text), norm_unit(unit)
        if len(re.sub(r"[^a-zäöüß]", "", t)) < 4:
            return None               # text is (almost) only an anonymisation token: nothing to match on
        best, best_score = None, 0.0
        for r in refs:
            if r.unit != u:
                continue
            score = SequenceMatcher(None, t, r.text).ratio()
            if len(r.text) >= 55 and len(t) > len(r.text) + 5:
                # old GAEB cut the reference's short text: compare only the part both texts have
                score = max(score, SequenceMatcher(None, t[:len(r.text)], r.text).ratio())
            if r.anonymised and len(r.text) >= 0.4 * len(t):
                # A word like "Edelstahl" was replaced by a token in the reference: compare the rest
                ref_core = r.text.strip(" -")
                pos = t.find(ref_core[:8]) if len(ref_core) >= 8 else -1
                if pos >= 0:
                    score = max(score, SequenceMatcher(None, t[pos:], ref_core).ratio())
            # Compare numbers only over the length both texts have: old GAEB cuts short texts at 70 chars
            n = min(len(t), len(r.text))
            if _numbers(t[:n].rsplit(" ", 1)[0]) != _numbers(r.text[:n].rsplit(" ", 1)[0]):
                score *= 0.7          # different sizes/thicknesses: don't trust the price
            if score > best_score:
                best, best_score = r, score
        return (best, best_score) if best and best_score >= min_score else None

    def match(self, text: str, unit: str, min_score: float = 0.75) -> Optional[tuple[RefPrice, float]]:
        return self._best(self.refs, text, unit, min_score)

    def by_keyword(self, keyword: str, unit: str) -> Optional[float]:
        """Median price (today's level) of references whose text contains the keyword, else default."""
        u = norm_unit(unit)
        hits = [self._today(r) for r in self.user + self.refs if r.unit == u and keyword in r.text]
        if len(hits) >= 2:
            return round(median(hits), 2)
        for kw, du, price in DEFAULT_PRICES:
            if kw == keyword and du == u:
                return price
        return hits[0] if hits else None

    def estimate(self, item: Item) -> tuple[Optional[float], str, float]:
        """(unit price at today's level, source description, confidence 0–1)."""
        if item.oz in self.overrides:
            return self.overrides[item.oz], "entered by you", 1.0
        if item.unit_price:
            return item.unit_price, "price in this LV", 1.0
        m = self._best(self.user, item.short_text, item.unit, 0.75)
        if m:
            ref, score = m
            return ref.unit_price, f"your price list: '{ref.text[:40]}'", round(score, 2)
        m = self.match(item.short_text, item.unit)
        if m:
            ref, score = m
            lifted = self._today(ref)
            note = f" (from {ref.year}, +{self.inflation:.0%}/yr)" if lifted != ref.unit_price else ""
            return lifted, f"similar item in {ref.source}{note}", round(score, 2)
        if item.oz in self.ai:
            price, reason = self.ai[item.oz]
            return price, f"AI estimate{': ' + reason if reason else ''} – please check", 0.4
        low = item.short_text.lower()
        if low.startswith("zulage"):  # surcharges are priced relative to another item; no default
            return None, "", 0.0
        u = norm_unit(item.unit)
        for kw, du, price in DEFAULT_PRICES:
            if kw in low and du == u:
                return price, "default table (placeholder)", 0.3
        return None, "", 0.0


if __name__ == "__main__":
    import sys

    from core.importer import load_any

    book = PriceBook.from_folder(sys.argv[1])
    print(f"reference prices: {len(book.refs)} (years: {sorted({r.year for r in book.refs})}), "
          f"inflation {book.inflation:.0%}/yr")
    for f in sys.argv[2:]:
        b = load_any(f)
        found = [(i, *book.estimate(i)) for i in b.items]
        priced = [x for x in found if x[1]]
        print(f"== {b.source_file}: {len(priced)}/{len(b.items)} items got a price")
        total = sum((i.qty or 0) * p for i, p, _, _ in priced)
        print(f"   estimated LV value: €{total:,.0f}")
        for i, p, src, conf in priced[:4]:
            print(f"   {i.oz:<12} {i.short_text[:45]:<45} €{p:>9,.2f}/{i.unit}  ({src}, {conf})")
