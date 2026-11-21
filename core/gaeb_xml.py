"""Parser for GAEB DA XML files (.X81-.X86, any 3.x version).

Usage:
    from core.gaeb_xml import parse_gaeb_xml
    boq = parse_gaeb_xml("data/sample/GAEB-[PROJEKT_004].X83")

GAEB structure (simplified):
    GAEB > Award > BoQ > BoQBody
        BoQCtgy (RNoPart, LblTx)        = a title / section, can nest
            BoQBody > BoQCtgy ...
            BoQBody > Itemlist
                Item (RNoPart)          = a position: Qty, QU, Description, flags
                Remark                  = text-only block (notes, conditions)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from lxml import etree

from core.models import BoQ, Complement, Item, Note

# Elements after which a line break belongs in plain text
_BLOCK_TAGS = {"p", "br", "li", "tr", "div"}
_EMPTY_FILL = re.compile(r"^[\s'\"._\-…]*$")


def _local(el) -> Optional[str]:
    """Tag name without namespace; None for comments and processing instructions."""
    return etree.QName(el).localname if isinstance(el.tag, str) else None


def _child(el, name: str):
    """First direct child with this local name, or None."""
    if el is None:
        return None
    for c in el:
        if _local(c) == name:
            return c
    return None


def _find(el, *path: str):
    """Follow a path of local names through direct children."""
    cur = el
    for name in path:
        cur = _child(cur, name)
        if cur is None:
            return None
    return cur


def _text(el) -> str:
    """Plain text of an element, with line breaks for paragraphs, <br> and list items.

    TextComplement blanks are rendered as "[label: value]" so the reader sees them in context.
    """
    if el is None:
        return ""
    parts: list[str] = []

    def walk(node):
        name = _local(node)
        if name is None:
            if node.tail:
                parts.append(node.tail)
            return
        if name == "TextComplement":
            caption = _text(_child(node, "ComplCaption")).strip().rstrip(":").strip()
            body = _text(_child(node, "ComplBody")).strip()
            parts.append(f"[{caption}: {body}]" if caption else f"[{body}]")
        else:
            if node.text:
                parts.append(node.text)
            for c in node:
                walk(c)
            if name in _BLOCK_TAGS:
                parts.append("\n")
        if node.tail:
            parts.append(node.tail)

    if el.text:
        parts.append(el.text)
    for c in el:
        walk(c)

    raw = "".join(parts).replace("\xa0", " ").replace("\t", " ")
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in raw.split("\n")]
    out: list[str] = []
    for ln in lines:  # collapse runs of empty lines into one
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip()


def _float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        try:  # German format "1.234,56"
            return float(s.replace(".", "").replace(",", "."))
        except ValueError:
            return None


def _complements(item_el) -> list[Complement]:
    result = []
    for tc in item_el.iter():
        if _local(tc) != "TextComplement":
            continue
        label = _text(_child(tc, "ComplCaption")).strip()
        value = _text(_child(tc, "ComplBody")).strip()
        result.append(
            Complement(
                label=label,
                kind=tc.get("Kind", ""),
                value=value,
                filled=not bool(_EMPTY_FILL.match(value)),
            )
        )
    return result


def _stlb_codes(item_el) -> list[str]:
    """Collect STLB-Bau catalogue references (catalogue name + work category + group)."""
    codes = []
    for st in item_el.iter():
        if _local(st) != "STLBBau":
            continue
        ctlg = _find(st, "STLBBauCtlg")
        name = _text(_find(ctlg, "CtlgName")) if ctlg is not None else ""
        wctg = _text(_find(ctlg, "WCtg")) if ctlg is not None else ""
        group = _text(_find(ctlg, "Group")) if ctlg is not None else ""
        code = "-".join(p for p in (name, wctg, group) if p)
        if code and code not in codes:
            codes.append(code)
    return codes


def _item_type(item_el) -> str:
    provis = _child(item_el, "Provis")
    if provis is not None and (provis.text or "").strip():
        return "optional"  # Bedarfsposition / Eventualposition
    if _child(item_el, "ALNGroupNo") is not None or _child(item_el, "ALNSerNo") is not None:
        return "alternative"
    lump = _child(item_el, "LumpSumItem")
    if lump is not None and (lump.text or "").strip().lower() == "yes":
        return "lump_sum"
    return "normal"


def _parse_item(item_el, oz_prefix: list[str], section_path: list[str]) -> Item:
    rno = item_el.get("RNoPart", "").strip()
    idx = item_el.get("RNoIndex", "").strip()
    oz_parts = [p for p in oz_prefix + [rno] if p]
    oz = ".".join(oz_parts) + (idx if idx else "")

    complete = _find(item_el, "Description", "CompleteText")
    short_text = " ".join(
        ln.strip() for ln in _text(_find(complete, "OutlineText", "OutlTxt", "TextOutlTxt")).split("\n") if ln.strip()
    )
    long_text = _text(_find(complete, "DetailTxt", "Text"))
    if not short_text and long_text:
        short_text = long_text.split("\n", 1)[0][:120]

    unit = _text(_child(item_el, "QU"))
    qty = _float(_text(_child(item_el, "Qty")))
    up = _float(_text(_child(item_el, "UP")))
    it = _float(_text(_child(item_el, "IT")))

    return Item(
        oz=oz,
        short_text=short_text,
        long_text=long_text,
        qty=qty,
        unit=unit,
        section_path=list(section_path),
        item_type=_item_type(item_el),
        complements=_complements(item_el),
        stlb_codes=_stlb_codes(item_el),
        unit_price=up,
        total_price=it,
        source_id=item_el.get("ID", ""),
    )


def _walk_body(body_el, oz_prefix: list[str], section_path: list[str], boq: BoQ) -> None:
    """Recursively walk a BoQBody: categories nest, item lists hold items and remarks."""
    for child in body_el:
        name = _local(child)
        if name == "BoQCtgy":
            rno = child.get("RNoPart", "").strip()
            # Some LVs put whole paragraphs into the title; keep the first line as the title
            lbl_lines = [ln for ln in _text(_child(child, "LblTx")).split("\n") if ln.strip()]
            title = lbl_lines[0].strip()[:100] if lbl_lines else ""
            sub = _child(child, "BoQBody")
            if sub is not None:
                _walk_body(sub, oz_prefix + [rno], section_path + [title or rno], boq)
        elif name == "Itemlist":
            for entry in child:
                ename = _local(entry)
                if ename == "Item":
                    boq.items.append(_parse_item(entry, oz_prefix, section_path))
                elif ename == "Remark":
                    txt = _text(_find(entry, "Description", "CompleteText", "DetailTxt", "Text"))
                    if not txt:
                        txt = _text(entry)
                    if txt:
                        boq.notes.append(Note(list(section_path), txt, entry.get("ID", "")))


def parse_gaeb_xml(path: str | Path) -> BoQ:
    """Parse a GAEB DA XML file into a BoQ. Raises ValueError if no BoQ is found."""
    path = Path(path)
    parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False, no_network=True)
    root = etree.parse(str(path), parser).getroot()

    prj = _find(root, "PrjInfo")
    project = _text(_child(prj, "LblPrj")) or _text(_child(prj, "NamePrj")) or path.stem
    currency = _text(_child(prj, "Cur")) or "EUR"
    program = _text(_find(root, "GAEBInfo", "ProgName"))
    award = _find(root, "Award")
    phase = _text(_child(award, "DP"))
    if not phase:  # fall back to the file extension, e.g. ".X83" -> "83"
        m = re.search(r"(\d{2})$", path.suffix)
        phase = m.group(1) if m else ""

    boq_el = _child(award, "BoQ") if award is not None else None
    if boq_el is None:
        boq_el = next((e for e in root.iter() if _local(e) == "BoQ"), None)
    if boq_el is None:
        raise ValueError(f"No BoQ element found in {path.name}")

    boq = BoQ(
        project=project,
        source_file=path.name,
        source_format="gaeb_xml",
        phase=phase,
        currency=currency,
        program=program,
    )

    # Preliminary notes at LV level (BoQInfo / AddText)
    for add in boq_el.iter():
        if _local(add) == "AddText":
            txt = _text(add)
            if txt:
                boq.notes.append(Note([], txt, add.get("ID", "")))

    body = _child(boq_el, "BoQBody")
    if body is not None:
        _walk_body(body, [], [], boq)
    return boq


if __name__ == "__main__":
    import json
    import sys

    for f in sys.argv[1:]:
        b = parse_gaeb_xml(f)
        types: dict[str, int] = {}
        for i in b.items:
            types[i.item_type] = types.get(i.item_type, 0) + 1
        open_bidder = sum(1 for i in b.items for c in i.complements if c.kind == "Bidder" and not c.filled)
        print(f"== {b.source_file} | project {b.project} | phase {b.phase} | {b.program}")
        print(f"   items: {len(b.items)}  notes: {len(b.notes)}  types: {types}  "
              f"open bidder blanks: {open_bidder}  with STLB: {sum(1 for i in b.items if i.stlb_codes)}")
        for i in b.items[:3]:
            print(f"   {i.oz:<14} {i.qty!s:>10} {i.unit:<5} {i.short_text[:60]!r}  [{i.section}]")
        if "--json" in sys.argv:
            print(json.dumps(b.to_dict(), ensure_ascii=False)[:500])
