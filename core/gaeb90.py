"""Parser for old GAEB 90 text files (.D81-.D86).

Fixed-width records of 80 characters; the first two characters are the record type:
    00  header, contains the OZ mask (e.g. "1122PPPPI")
    11  section start (OZ)          12  section title
    21  item: OZ, quantity, unit    23  item prices: unit price, total
    25  short text                  26  long text line
Columns 73-80 hold a line counter and are ignored.

Main use here: the priced files (.D84 offer, .D86 award) give real reference prices.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from core.models import BoQ, Item

_MASK = re.compile(r"([1-5]{2,}P+I?)")
_NUM = re.compile(r"\d{6,}")
_UMLAUT = re.compile(r"[äöüÄÖÜß]")


def _decode(raw: bytes) -> str:
    """GAEB 90 files are either DOS (cp850) or Windows (cp1252) encoded; pick the one with more umlauts."""
    best, best_score = raw.decode("cp850", errors="replace"), -1
    for enc in ("cp850", "cp1252"):
        txt = raw.decode(enc, errors="replace")
        score = len(_UMLAUT.findall(txt))
        if score > best_score:
            best, best_score = txt, score
    return best


def _split_oz(field: str, mask: str) -> str:
    """Turn the raw OZ field into '01.01.0010' using the mask from record 00 (e.g. '1122PPPPI')."""
    if not mask:
        return ".".join(field.split())
    parts, pos = [], 0
    for ch in dict.fromkeys(mask):  # unique symbols in order: '1', '2', 'P', 'I'
        n = mask.count(ch)
        chunk = field[pos:pos + n].strip()
        pos += n
        if not chunk:
            continue
        if ch == "I" and parts:
            parts[-1] += chunk          # index letter sticks to the position number
        else:
            parts.append(chunk)
    return ".".join(parts)


def _qty(s: str) -> Optional[float]:
    s = s.strip()
    return int(s) / 1000 if s.isdigit() else None


def parse_gaeb90(path: str | Path) -> BoQ:
    path = Path(path)
    lines = _decode(path.read_bytes()).splitlines()
    phase = re.search(r"(\d{2})$", path.suffix)
    boq = BoQ(project=path.stem, source_file=path.name, source_format="gaeb90",
              phase=phase.group(1) if phase else "")

    mask = ""
    sections: dict[str, str] = {}      # section OZ -> title
    section_stack: list[str] = []
    current: Optional[Item] = None
    current_section_oz = ""

    for line in lines:
        rec, body = line[:2], line[2:72]
        if rec == "00":
            m = _MASK.search(line)
            mask = m.group(1) if m else ""
        elif rec == "01":
            boq.project = body.strip() or boq.project
        elif rec == "11":
            current_section_oz = _split_oz(body[:9], mask)
        elif rec == "12":
            title = body.strip()
            sections[current_section_oz] = title
            depth = current_section_oz.count(".") + 1
            section_stack = section_stack[: depth - 1] + [title]
        elif rec == "21":
            oz = _split_oz(body[:9], mask)
            unit = body[32:36].strip()
            current = Item(oz=oz, short_text="", long_text="", qty=_qty(body[21:32]), unit=unit,
                           section_path=list(section_stack))
            flags = body[9:12]
            if "B" in flags or "E" in flags:
                current.item_type = "optional"
            boq.items.append(current)
        elif rec == "23" and current is not None:
            nums = _NUM.findall(body[9:])
            if len(nums) >= 2:
                total = int(nums[1]) / 100
                current.total_price = total
                if current.qty:
                    current.unit_price = round(total / current.qty, 2)
            if current.unit and current.unit.lower().startswith("psch"):
                current.item_type = "lump_sum"
        elif rec == "25" and current is not None:
            current.short_text = (current.short_text + " " + body.strip()).strip()
        elif rec == "26" and current is not None:
            txt = body.strip()
            if txt:
                current.long_text = (current.long_text + "\n" + txt).strip()
    return boq


if __name__ == "__main__":
    import sys

    for f in sys.argv[1:]:
        b = parse_gaeb90(f)
        priced = [i for i in b.items if i.unit_price]
        print(f"== {b.source_file}: {len(b.items)} items, {len(priced)} priced, "
              f"{sum(1 for i in b.items if i.short_text)} with text")
        for i in priced[:5]:
            print(f"   {i.oz:<12} {i.qty!s:>8} {i.unit:<5} EP {i.unit_price:>10,.2f}  {i.short_text[:55]}")
