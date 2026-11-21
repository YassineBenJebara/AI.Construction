"""Shared data model for LV Risk Check.

Every parser (GAEB XML, GAEB 90, PDF, Excel) must produce a `BoQ` made of these objects,
so the checks, the UI and the simulation never care which file format the LV came from.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Complement:
    """A blank inside an item text that someone must fill in (GAEB TextComplement)."""

    label: str            # e.g. "Hersteller Pumpe:"
    kind: str             # "Bidder" = contractor must fill, "Owner" = filled by client
    value: str            # current content, often just "......"
    filled: bool          # False if the content is only dots/underscores/empty


@dataclass
class Item:
    """One LV position (Leistungsposition)."""

    oz: str                          # ordinal number, e.g. "01.02.0010"
    short_text: str                  # Kurztext
    long_text: str                   # Langtext
    qty: Optional[float]             # None if missing
    unit: str                        # e.g. "m3", "m2", "psch", "St"
    section_path: list[str]          # titles from top to bottom, e.g. ["Rohbau", "Decken"]
    item_type: str = "normal"        # normal / optional / lump_sum / alternative
    complements: list[Complement] = field(default_factory=list)
    stlb_codes: list[str] = field(default_factory=list)   # STLB-Bau catalogue references, if any
    unit_price: Optional[float] = None                     # only in priced files (X84, D84, D86)
    total_price: Optional[float] = None
    source_id: str = ""              # ID attribute in the source file, for traceability

    @property
    def section(self) -> str:
        return " > ".join(self.section_path)

    @property
    def text(self) -> str:
        """Short + long text, for keyword checks."""
        return f"{self.short_text}\n{self.long_text}".strip()


@dataclass
class Note:
    """A text-only block (GAEB Remark): preliminary notes, technical conditions, hints."""

    section_path: list[str]
    text: str
    source_id: str = ""


@dataclass
class Risk:
    """One finding from a check round.

    exposure_eur = probability × cost_if_happens_eur  (the money probably lost if nothing is done)
    """

    rule_id: str                     # e.g. "R1.4"
    stage: int                       # 1 simple / 2 completeness / 3 text
    title: str                       # short, e.g. "Duplicate item"
    reason: str                      # plain-language explanation shown to the estimator
    oz: Optional[str] = None         # affected item, None if something is missing entirely
    related_oz: list[str] = field(default_factory=list)
    cost_if_happens_eur: float = 0.0
    probability: float = 0.0
    obvious: bool = False            # obvious gaps must be asked (right to claim)
    tag: str = "flag"                # ask / price_in / document / get_quote / flag
    question: str = ""               # draft question to the client, if tag == ask
    status: str = "open"             # open / approved / dismissed

    @property
    def exposure_eur(self) -> float:
        return round(self.cost_if_happens_eur * self.probability, 2)


@dataclass
class BoQ:
    """A whole LV."""

    project: str
    source_file: str
    source_format: str               # "gaeb_xml", "gaeb90", "pdf", "excel"
    phase: str                       # GAEB phase, e.g. "83" = tender without prices
    items: list[Item] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    currency: str = "EUR"
    program: str = ""                # software that produced the file, e.g. "ORCA AVA"

    def to_dict(self) -> dict:
        return asdict(self)
