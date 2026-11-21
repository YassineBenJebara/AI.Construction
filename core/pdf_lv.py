"""Parser for LV printouts as PDF (text-based, not scans).

Works on the common AVA printout layout:
    1.1.            Section title
    1.1.10.         Short text
                    long text lines ...
                    Angebotenes Fabrikat: ..........        <- blank the bidder must fill in
                                          4,000 St   ..........  ..........   <- quantity line
Page headers/footers (company, project, "Übertrag", "Seite") are removed first.

Text extraction uses `pdftotext -layout` (poppler) when installed, otherwise pdfplumber.
Layouts this parser can't read return few or no items; those can go to the LLM fallback later.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from core.models import BoQ, Complement, Item, Note

OZ_LINE = re.compile(r"^(\.?\d{1,3}(?:\.\d{1,5})*\.?)\s{2,}(\S.*)$")   # also ".1" style numbering
# quantity + unit, followed only by price blanks (dots/underscores), by unit price + total (priced offers),
# or by nothing. Anything else (e.g. "290,88 ü. NN, Geländehöhe") is long text, not a quantity line.
QTY_LINE = re.compile(
    r"^\s{15,}(\d{1,3}(?:\.\d{3})*,\d{1,3})\s+([A-Za-zÄÖÜ][A-Za-zäöüÄÖÜ²³0-9/]{0,7})"
    r"\s*(?:[._]{3,}.*|(\d{1,3}(?:\.\d{3})*,\d{2,3})\s+(\d{1,3}(?:\.\d{3})*,\d{2}))?\s*$"
)
BLANK = re.compile(r"\.{6,}|_{6,}")
NOISE = [
    re.compile(p, re.I) for p in (
        r"^\s*Druckdatum", r"Seite:\s*\d+", r"^\s*Übertrag", r"^\s*\[(FIRMA|ADRESSE|BILD|EMAIL|TELEFON)_",
        r"^\s*Tel\.", r"^\s*(Anfrage|Angebot|Leistungsverzeichnis|Ausschreibung)\s*$", r"^\s*Projekt:",
        r"^\s*LV:", r"^\s*OZ\s+Leistungsbeschreibung", r"^\s*in EUR", r"^\s*Summe\b", r"^\s*Gesamtsumme",
        r"^\s*Zusammenstellung",
    )
]
OPTIONAL_HINT = re.compile(r"bedarfsposition|eventualposition|\bnur auf anordnung", re.I)
ALTERNATIVE_HINT = re.compile(r"alternativposition|wahlposition", re.I)
MARKER = re.compile(r"^\*{2,}\s*(grundposition|wahlposition|alternativposition|bedarfsposition|eventualposition)", re.I)


def _layout_pdfium(path: Path, cols: int = 150) -> str:
    """Rebuild a pdftotext-like layout from pypdfium2 text boxes (pure Python, works on Windows).

    pdfplumber splits words in these PDFs ("L eistung"), pypdfium2 reads them cleanly but without
    indentation. So: take each text box with its position, group boxes into lines by vertical centre,
    place each box at a column proportional to its x position, then remove the page's left margin.
    """
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    pages_out = []
    for page in pdf:
        width, height = page.get_size()
        tp = page.get_textpage()
        boxes = []
        for i in range(tp.count_rects()):
            left, bottom, right, top = tp.get_rect(i)
            txt = tp.get_text_bounded(left, bottom, right, top).replace("\r", "").replace("\n", " ").strip()
            if txt:
                boxes.append(((height - (top + bottom) / 2), left, right, txt))
        boxes.sort()
        rows, current, row_y = [], [], None
        for y, left, right, txt in boxes:   # boxes within 3 pt vertically form one line
            if row_y is None or abs(y - row_y) <= 3:
                current.append((left, right, txt))
                row_y = y if row_y is None else row_y
            else:
                rows.append(current)
                current, row_y = [(left, right, txt)], y
        if current:
            rows.append(current)
        lines = []
        for row in rows:
            line, prev_right = "", None
            for left, right, txt in sorted(row):
                gap = None if prev_right is None else left - prev_right
                if gap is not None and gap < 1.0:
                    line += txt                      # touching boxes: same word (one-letter-per-box PDFs)
                elif gap is not None and gap < 8.0:
                    line += " " + txt                # normal word gap
                else:
                    col = int(left / width * cols)   # real column jump: keep the layout
                    if len(line) < col:
                        line += " " * (col - len(line))
                    elif line and not line.endswith(" "):
                        line += " "
                    line += txt
                prev_right = right
            lines.append(line.rstrip())
        indents = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
        margin = min(indents) if indents else 0
        pages_out.append("\n".join(ln[margin:] if len(ln) >= margin else ln for ln in lines))
    return "\n".join(pages_out)


def extract_text(path: Path) -> str:
    """Layout-preserving text of the whole PDF: pdftotext if installed, else pypdfium2 (pure Python)."""
    if shutil.which("pdftotext"):
        res = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, timeout=120)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout
    return _layout_pdfium(path)


def _num(s: str) -> Optional[float]:
    try:
        return float(s.replace(".", "").replace(",", "."))
    except ValueError:
        return None


def _is_noise(line: str) -> bool:
    return any(p.search(line) for p in NOISE)


def _meta(text: str) -> tuple[str, str]:
    project = trade = ""
    for line in text.splitlines()[:80]:
        m = re.match(r"^\s*Projekt:\s+(.*)$", line)
        if m and not project:
            project = re.sub(r"\s{2,}", " ", m.group(1)).strip()
        m = re.match(r"^\s*LV:\s+(.*)$", line)
        if m and not trade:
            trade = re.sub(r"\s{2,}", " ", m.group(1)).strip()
    return project, trade


def _complements(lines: list[str]) -> list[Complement]:
    out = []
    for ln in lines:
        if BLANK.search(ln):
            label = BLANK.split(ln)[0].strip(" :")
            out.append(Complement(label=label[:60] or "?", kind="Bidder", value="......", filled=False))
    return out


def parse_pdf_lv(path: str | Path) -> BoQ:
    path = Path(path)
    text = extract_text(path)
    project, trade = _meta(text)
    boq = BoQ(project=f"{project} · {trade}".strip(" ·") or path.stem, source_file=path.name,
              source_format="pdf", phase="83" if "Anfrage" in text[:3000] else "")

    sections: dict[str, str] = {}                 # OZ prefix -> title
    pending: Optional[tuple[str, str, list[str]]] = None  # (oz, first line, following lines)
    prelude: list[str] = []                        # text before the first OZ = notes

    def section_path(oz: str) -> list[str]:
        parts = oz.split(".")
        path_titles = []
        for k in range(1, len(parts)):
            key = ".".join(parts[:k])
            if key in sections:
                path_titles.append(sections[key])
        return path_titles

    def close_as_section():
        nonlocal pending
        if pending:
            oz, first, rest = pending
            sections[oz] = first.strip()
            body = "\n".join(r.strip() for r in rest if r.strip())
            if body:  # text under a title without a quantity = preliminary note for that section
                boq.notes.append(Note(section_path(oz) + [first.strip()], body))
        pending = None

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or _is_noise(line):
            continue
        m_oz = OZ_LINE.match(line)
        m_qty = QTY_LINE.match(line)
        if m_oz and not m_qty:
            close_as_section()
            pending = (m_oz.group(1).rstrip("."), m_oz.group(2), [])
            continue
        if m_qty and pending:
            oz, first, rest = pending
            long_lines = [r.strip() for r in rest if r.strip() and not BLANK.fullmatch(r.strip())]
            marker = ""
            if MARKER.match(first.strip()) and long_lines:
                # "*** Wahlposition 1.1 zu 1.0": the real short text is the next line
                marker = first.strip()
                first = long_lines.pop(0)
            # The first long-text line often repeats the short text; drop exact repeats
            if long_lines and long_lines[0] == first.strip():
                long_lines = long_lines[1:]
            long_text = "\n".join(long_lines).strip()
            unit = m_qty.group(2)
            item = Item(
                oz=oz, short_text=first.strip(), long_text=long_text, qty=_num(m_qty.group(1)), unit=unit,
                section_path=section_path(oz), complements=_complements(rest),
            )
            if m_qty.group(3) and m_qty.group(4):      # priced offer: unit price and total on the line
                item.unit_price, item.total_price = _num(m_qty.group(3)), _num(m_qty.group(4))
            full = f"{marker}\n{item.short_text}\n{item.long_text}"
            if marker:
                item.long_text = f"{marker}\n{item.long_text}".strip()
            if ALTERNATIVE_HINT.search(marker or ""):
                item.item_type = "alternative"
            elif OPTIONAL_HINT.search(full):
                item.item_type = "optional"
            elif ALTERNATIVE_HINT.search(full):
                item.item_type = "alternative"
            elif unit.lower().startswith("psch"):
                item.item_type = "lump_sum"
            boq.items.append(item)
            pending = None
            continue
        if pending:
            pending[2].append(line)
        elif not boq.items:
            prelude.append(line.strip())
    close_as_section()

    if prelude:
        boq.notes.insert(0, Note([], "\n".join(prelude)))
    return boq


if __name__ == "__main__":
    import sys

    for f in [a for a in sys.argv[1:] if not a.startswith("-")]:
        b = parse_pdf_lv(f)
        blanks = sum(len(i.complements) for i in b.items)
        types: dict[str, int] = {}
        for i in b.items:
            types[i.item_type] = types.get(i.item_type, 0) + 1
        print(f"{len(b.items):>4} items {len(b.notes):>3} notes {blanks:>3} blanks  {Path(f).name[:42]:<42} {b.project[:45]}")
        if "-v" in sys.argv:
            for i in b.items[:3]:
                print(f"       {i.oz:<10} {i.qty!s:>9} {i.unit:<5} {i.short_text[:55]}  [{i.section}]")
