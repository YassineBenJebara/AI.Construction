"""One entry point for every LV format, plus combining several trade LVs into one project."""
from __future__ import annotations

import re
from pathlib import Path

from core.models import BoQ

GAEB_XML = {".x81", ".x82", ".x83", ".x84", ".x85", ".x86"}
GAEB_90 = {".d81", ".d82", ".d83", ".d84", ".d85", ".d86"}
PDF = {".pdf"}
SUPPORTED = GAEB_XML | GAEB_90 | PDF


def load_any(path: str | Path) -> BoQ:
    """Pick the right parser from the file extension."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in GAEB_XML:
        from core.gaeb_xml import parse_gaeb_xml
        return parse_gaeb_xml(path)
    if suf in GAEB_90:
        from core.gaeb90 import parse_gaeb90
        return parse_gaeb90(path)
    if suf in PDF:
        from core.pdf_lv import parse_pdf_lv
        return parse_pdf_lv(path)
    raise ValueError(f"Unsupported format: {suf}")


def trade_name(boq: BoQ, fallback: str) -> str:
    """Readable trade name. Prefer the file name ('LV_14a_Betonkernaktivierung.pdf' -> '14a Betonkernaktivierung'),
    because the LV header is often cryptic or anonymised."""
    stem = Path(boq.source_file).stem
    m = re.match(r"LV_(\w+?)_(.+)$", stem)
    if m:
        return f"{m.group(1)} {m.group(2).replace('_', ' ')}"
    if "·" in boq.project:
        return boq.project.split("·")[-1].strip()
    return fallback


def combine(boqs: list[BoQ], project: str) -> BoQ:
    """Merge several trade LVs into one project BoQ.

    Each item's OZ gets the trade as prefix so numbers stay unique ("Rohbau 1.1.10"), and the
    trade becomes the top level of the section path. Needed for cross-trade checks (gaps between lots).
    """
    combined = BoQ(project=project, source_file=f"{len(boqs)} LVs", source_format="project", phase="83")
    for b in boqs:
        trade = trade_name(b, Path(b.source_file).stem)
        for it in b.items:
            it.oz = f"{trade} {it.oz}"
            it.section_path = [trade] + it.section_path
            combined.items.append(it)
        for n in b.notes:
            n.section_path = [trade] + n.section_path
            combined.notes.append(n)
    return combined


def load_project(folder: str | Path, pattern: str = "LV_*.pdf") -> BoQ:
    """Load all trade LVs matching the pattern in a folder as one project."""
    files = sorted(Path(folder).glob(pattern))
    boqs = [load_any(f) for f in files]
    name = boqs[0].project.split("·")[0].strip() if boqs else "Project"
    return combine(boqs, name)
