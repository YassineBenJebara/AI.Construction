"""Risk report as an Excel file – the estimator's working document.

Sheets:
    Summary      – LV, € at risk, recommended bid
    Risks        – all findings ranked by € at risk, with decision and tag
    Questions    – ready-to-send questions to the client (Bieterfragen), ranked by € and deadline
    Price in     – markups to add to items
    Assumptions  – assumptions for the internal calculation (not for the offer in public tenders)
    Get quotes   – specialist work to send to subcontractors
"""
from __future__ import annotations

from datetime import date
from io import BytesIO
from typing import Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from core.models import BoQ, Risk

HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
HEADER_FONT = Font(color="FFFFFF", bold=True)


def _sheet(wb: Workbook, title: str, headers: list[str], rows: list[list], widths: list[int]):
    ws = wb.create_sheet(title)
    ws.append(headers)
    for c in ws[1]:
        c.fill, c.font = HEADER_FILL, HEADER_FONT
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    return ws


def build_report(boq: BoQ, risks: list[Risk], bid: Optional[dict] = None,
                 question_deadline: Optional[date] = None) -> bytes:
    active = sorted([r for r in risks if r.status != "dismissed"], key=lambda r: -r.exposure_eur)
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    total = sum(r.exposure_eur for r in active)
    summary = [
        ("LV", boq.project),
        ("Source", f"{boq.source_file} ({boq.source_format})"),
        ("Items", len(boq.items)),
        ("Findings (not dismissed)", len(active)),
        ("€ at risk (probability × cost)", round(total, 2)),
        ("Questions to the client", sum(1 for r in active if r.tag == "ask" and r.question)),
        ("Report date", date.today().isoformat()),
    ]
    if question_deadline:
        summary.append(("Send questions by", question_deadline.isoformat()))
    if bid:
        summary += [
            ("Recommended bid (€)", round(bid["bid"], 2)),
            ("Markup on cost", f"{bid['markup']:+.1%}"),
            ("Chance of winning", f"{bid['win_prob']:.0%}"),
            ("Expected profit (€)", round(bid["expected_profit"], 2)),
            ("Wins that lose money", f"{bid['loss_if_win_prob']:.0%}"),
            ("Risks priced in (€)", round(bid.get("priced_in", 0), 2)),
        ]
    for k, v in summary:
        ws.append([k, v])
    for c in ws["A"]:
        c.font = Font(bold=True)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 34, 70
    ws.append([])
    ws.append(["€ values are estimates (probability × cost). Reference prices come from priced past LVs where "
               "available, otherwise placeholders or AI estimates, as stated per finding. The estimator decides."])

    _sheet(wb, "Risks",
           ["€ at risk", "Cost if it happens (€)", "Probability", "Round", "Rule", "OZ", "Finding", "Why",
            "Tag", "Decision"],
           [[r.exposure_eur, r.cost_if_happens_eur, r.probability, r.stage, r.rule_id, r.oz or "–", r.title,
             r.reason, r.tag, r.status] for r in active],
           [11, 13, 11, 7, 7, 22, 34, 80, 10, 10])

    qs = [r for r in active if r.tag == "ask" and r.question]
    _sheet(wb, "Questions",
           ["#", "€ protected", "OZ", "Question to the client (Bieterfrage)", "Send by"],
           [[n, r.exposure_eur, r.oz or "–", r.question, question_deadline.isoformat() if question_deadline else ""]
            for n, r in enumerate(qs, 1)],
           [5, 12, 22, 100, 12])

    _sheet(wb, "Price in", ["€ to add", "OZ", "Reason"],
           [[r.exposure_eur, r.oz or "–", f"{r.title}: {r.reason}"] for r in active if r.tag == "price_in"],
           [12, 22, 110])

    _sheet(wb, "Assumptions", ["OZ", "Assumption to record in the calculation", "Note"],
           [[r.oz or "–", f"{r.title}: {r.reason}",
             "Internal calculation (Urkalkulation). In public tenders do not add own conditions to the offer."]
            for r in active if r.tag == "document"],
           [22, 90, 50])

    _sheet(wb, "Get quotes", ["€ at risk", "OZ (first item)", "Specialist work", "Details"],
           [[r.exposure_eur, r.oz or "–", r.title, r.reason] for r in active if r.tag == "get_quote"],
           [12, 22, 34, 90])

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
