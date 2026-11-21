"""LV Risk Check – Streamlit app.

Run from the repo root:
    python -m streamlit run app/main.py --server.headless true
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Make `core` importable when Streamlit runs this file directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.importer import SUPPORTED, load_any, load_project  # noqa: E402
from core.models import BoQ, Risk  # noqa: E402
from core.prices import PriceBook  # noqa: E402
from core.rules_round1 import run_round1  # noqa: E402
from core.rules_round2 import r2_2_required_items, run_round2  # noqa: E402
from core.llm import LLM  # noqa: E402
from core.rules_round3 import DEFAULT_OWN_TRADES, ai_unit_prices, find_missing, review_items, to_risks  # noqa: E402
from core.triage import triage  # noqa: E402
from core.ai_prices import classify_and_price, specialist_risks  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from app.bid_chart import bid_chart, paths_chart, profit_chart, tenders_chart
from app.bidders import bidder_section
from core.simulation import SimInput, open_risks_from, simulate  # noqa: E402
from core.report import build_report  # noqa: E402

TAGS = ["ask", "price_in", "document", "get_quote", "flag"]

SAMPLE_DIR = ROOT / "data" / "private"  # challenge LVs, git-ignored
LV_SUFFIXES = {".x83", ".x84", ".x86", ".d83", ".d84", ".d86", ".pdf"}   # pickable in the sidebar
PROJECT_OPTION = "▶ Demo project 79-222 (all trade LVs, PDF)"

# Colours: change these to match your .streamlit/config.toml (BLUE_FILL = same blue as RGB with 12 % opacity)
BLUE = "#1F3A5F"
BLUE_FILL = "rgba(31,58,95,0.12)"
LIGHT = "#F3F6FA"
BORDER = "#E1E8F0"

st.set_page_config(page_title="LV Risk Check", page_icon="🏗️", layout="wide")


def inject_style() -> None:
    """Spacing, metric cards, step headers. CSS selectors can change between Streamlit versions."""
    st.markdown(
        f"""
        <style>
        .block-container {{padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1400px;}}
        h1 {{font-size: 1.9rem; margin-bottom: 0.2rem;}}
        .block-container h2 {{border-bottom: 2px solid {BLUE}; padding-bottom: 0.3rem; margin-top: 2rem;}}
        h3 {{margin-top: 1.2rem;}}
        div[data-testid="stMetric"] {{
            background: {LIGHT}; border: 1px solid {BORDER}; border-radius: 10px; padding: 0.7rem 1rem;
        }}
        div[data-testid="stMetricLabel"] p {{font-size: 0.8rem; color: #5B6B7F;}}
        div[data-testid="stMetricValue"] {{font-size: 1.6rem;}}
        footer {{visibility: hidden;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Reading LV …")
def load_boq(file_bytes: bytes, file_name: str) -> BoQ:
    """Write the upload to a temp file and parse it with the matching reader. Cached per file content."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Format {suffix} not supported. Use GAEB (.X83/.D83 …) or PDF.")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        boq = load_any(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    boq.source_file = file_name
    return boq


@st.cache_data(show_spinner="Reading all trade LVs of the project …")
def load_demo_project() -> BoQ:
    return load_project(SAMPLE_DIR, "LV_*.pdf")


def items_table(boq: BoQ) -> pd.DataFrame:
    rows = []
    for i in boq.items:
        open_blanks = sum(1 for c in i.complements if c.kind == "Bidder" and not c.filled)
        rows.append(
            {
                "OZ": i.oz,
                "Short text": i.short_text,
                "Qty": i.qty,
                "Unit": i.unit,
                "Type": i.item_type,
                "Section": i.section,
                "Open bidder blanks": open_blanks,
                "Long text": i.long_text,
            }
        )
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Loading reference prices …")
def load_reference_prices():
    """Reference prices from all priced GAEB files (.D84/.D86/.X84/.X86) in data/private."""
    return PriceBook.from_folder(SAMPLE_DIR).refs


def make_pricebook(inflation: float, csv_bytes: bytes | None, overrides: dict) -> tuple[PriceBook, list[str]]:
    """A fresh PriceBook per run: cached reference prices + inflation + own CSV + typed-in prices."""
    book = PriceBook(inflation=inflation)
    book.refs = load_reference_prices()
    problems: list[str] = []
    if csv_bytes:
        _, problems = book.load_csv(csv_bytes)
    book.overrides = dict(overrides)
    return book, problems


def findings_table(risks: list[Risk]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Approve": r.status != "dismissed",
                "€ at risk": r.exposure_eur,
                "Rule": r.rule_id,
                "OZ": r.oz or "–",
                "Finding": r.title,
                "Why": r.reason,
                "Probability": r.probability,
                "Tag": r.tag,
                "Question to client": r.question,
            }
            for r in risks
        ]
    )


def open_exposure(risks: list[Risk]) -> float:
    """€ at risk from findings the estimator has not dismissed."""
    return round(sum(r.exposure_eur for r in risks if r.status != "dismissed"), 2)


def summary_banner(risks: dict, bid: dict | None) -> None:
    """Five big numbers at the top of the page."""
    groups = [risks.get("spec") or [], risks.get("r1") or [], risks.get("r2") or [], risks.get("r3") or []]
    not_dismissed = [r for g in groups for r in g if r.status != "dismissed"]
    to_act_on = [r for r in not_dismissed if r.tag != "flag"]
    exposure = sum(r.exposure_eur for r in not_dismissed)
    questions = sum(1 for r in to_act_on if r.tag == "ask" and r.question)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("€ at risk", f"€{exposure:,.0f}", help="Probability × cost, findings not dismissed")
    c2.metric("Findings to act on", len(to_act_on))
    c3.metric("Questions to send", questions)
    c4.metric("Recommended bid", f"€{bid['bid']:,.0f}" if bid else "–")
    c5.metric("Chance of winning", f"{bid['win_prob']:.0%}" if bid else "–")


def round_view(title: str, key: str, risks: list[Risk]) -> None:
    """Show one approval round: real findings first, info flags folded away."""
    st.subheader(title)
    if not risks:
        st.success("No findings in this round.")
        return

    main_risks = [r for r in risks if r.tag != "flag"]
    info = [r for r in risks if r.tag == "flag"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Findings to decide", len(main_risks))
    c2.metric("€ at risk in this round", f"€{open_exposure(risks):,.0f}")
    c3.metric("Info flags", len(info))

    for label, subset, sub_key in (("Findings", main_risks, "main"), (f"Info flags ({len(info)})", info, "info")):
        if not subset:
            continue
        container = st.container() if sub_key == "main" else st.expander(label)
        with container:
            edited = st.data_editor(
                findings_table(subset),
                key=f"{key}_{sub_key}",
                hide_index=True,
                width="stretch",
                disabled=["€ at risk", "Rule", "OZ", "Finding", "Why"],
                column_config={
                    "Approve": st.column_config.CheckboxColumn(help="Untick to dismiss this finding"),
                    "€ at risk": st.column_config.NumberColumn(format="€ %.0f", help="probability × cost if it happens"),
                    "Probability": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=0.05,
                                                                 help="Your estimate: how likely the cost really hits you"),
                    "Tag": st.column_config.SelectboxColumn(options=TAGS),
                    "Why": st.column_config.TextColumn(width="large"),
                    "Question to client": st.column_config.TextColumn(width="large"),
                },
            )
            # write the estimator's decisions back onto the Risk objects
            for r, (_, row) in zip(subset, edited.iterrows()):
                r.status = "approved" if row["Approve"] else "dismissed"
                r.probability = float(row["Probability"])
                r.tag = row["Tag"]
                r.question = row["Question to client"]


def main() -> None:
    inject_style()

    # ---- Sidebar (runs first so the caption below can depend on the chosen model)
    with st.sidebar:
        st.header("Import")
        upload = st.file_uploader("Upload an LV (GAEB or PDF)", type=sorted(s[1:] for s in SUPPORTED))
        samples = sorted(p.name for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in LV_SUFFIXES)
        has_project = any(SAMPLE_DIR.glob("LV_*.pdf"))
        sample = st.selectbox("…or pick a sample", ["—"] + ([PROJECT_OPTION] if has_project else []) + samples)

        with st.expander("Prices", expanded=False):
            inflation = st.number_input("Construction price increase per year (%)", 0.0, 15.0, 3.0, 0.5,
                                        help="Lifts old reference prices to today. Check the Destatis "
                                             "Baupreisindex and adjust.") / 100
            price_csv = st.file_uploader("Your own price list (CSV: text; unit; price)", type=["csv", "txt"],
                                         help="Subcontractor quotes or past calculations. Your prices beat "
                                              "all reference prices.")

        with st.expander("AI settings", expanded=not os.environ.get("ANTHROPIC_API_KEY")):
            provider = st.radio("Model", ["claude", "ollama"], horizontal=True,
                                format_func=lambda p: "Claude API" if p == "claude" else "Local (Ollama)",
                                help="Local keeps all data on this machine. Claude is used for the hackathon (anonymised data).")
            api_key = st.text_input("Anthropic API key", type="password", help="Or set ANTHROPIC_API_KEY") \
                if provider == "claude" else ""
            own_trades = st.text_input("Our own trades", ", ".join(DEFAULT_OWN_TRADES),
                                       help="Items outside these trades are flagged as specialist work (get quote).")

    # ---- Title, honest privacy line, banner placeholder
    st.title("LV Risk Check")
    if provider == "ollama":
        st.caption("Runs on this computer · your LV and prices never leave it")
    else:
        st.caption("Rules, prices and simulation run on this computer · LV text goes to the Claude API only when "
                   "you click an AI button (swappable for a local model)")
    st.caption("Step 1 Prices · Step 2 Checks · Step 3 Bid · Step 4 Report")
    banner_slot = st.container()

    try:
        if upload is not None:
            name = upload.name
            boq = load_boq(upload.getvalue(), name)
        elif sample == PROJECT_OPTION:
            name = "project-79-222"
            boq = load_demo_project()
        elif sample != "—":
            name = sample
            boq = load_boq((SAMPLE_DIR / sample).read_bytes(), sample)
        else:
            st.info("Upload an LV or pick a sample in the sidebar to start.")
            return
    except Exception as exc:  # show parsing problems instead of crashing the app
        st.error(f"Could not read the LV: {exc}")
        return

    check_site_setup = st.sidebar.checkbox(
        "Check project-wide site setup",
        value=upload is None and sample == PROJECT_OPTION,
        key=f"check_site_setup::{name}",
        help="Enable for a full project or when this tender includes project-wide site setup.",
    )

    # ---- The LV
    st.subheader(f"{boq.project} · {boq.source_file}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Items", len(boq.items))
    c2.metric("Notes / conditions", len(boq.notes))
    c3.metric("Lump-sum items", sum(1 for i in boq.items if i.item_type == "lump_sum"))
    c4.metric("Optional items", sum(1 for i in boq.items if i.item_type == "optional"))
    st.caption(f"GAEB phase {boq.phase} · created with {boq.program or 'unknown software'}")

    df = items_table(boq)
    with st.expander(f"All items ({len(boq.items)})"):
        st.dataframe(
            df.drop(columns=["Long text"]),
            width="stretch",
            hide_index=True,
            column_config={"Qty": st.column_config.NumberColumn(format="%.3f")},
        )

    with st.expander("Item details"):
        if not df.empty:
            oz = st.selectbox("Item", df["OZ"].tolist())
            row = df[df["OZ"] == oz].iloc[0]
            st.markdown(f"**{row['OZ']} – {row['Short text']}**  \n{row['Qty']} {row['Unit']} · {row['Section']}")
            st.text(row["Long text"])

    with st.expander(f"Notes and conditions ({len(boq.notes)})"):
        for n in boq.notes:
            st.markdown(f"**{' > '.join(n.section_path) or 'LV level'}**")
            st.text(n.text[:2000])

    # Findings live in session state per file, so the estimator's decisions survive reruns
    state_key = f"risks::{name}"
    ov_key = f"overrides::{name}"
    overrides = st.session_state.setdefault(ov_key, {})
    book, csv_problems = make_pricebook(inflation, price_csv.getvalue() if price_csv else None, overrides)
    if price_csv:
        st.sidebar.caption(f"Own prices loaded: {len(book.user)}" + (f" · {len(csv_problems)} rows skipped"
                                                                      if csv_problems else ""))
    ai2 = st.session_state.get(f"ai2::{name}", {})          # step-1 AI: trades, specialist flags, AI prices
    book.ai = {oz: (v["unit_price_eur"], v.get("price_reason", "")) for oz, v in ai2.items() if v.get("unit_price_eur")}
    if state_key not in st.session_state:
        st.session_state[state_key] = {"r1": run_round1(boq), "r2": run_round2(boq, book), "r3": None}
    risks = st.session_state[state_key]

    round2_findings = risks["r2"]
    if check_site_setup:
        if "r2_with_site_setup" not in risks:
            site_setup = r2_2_required_items(boq, book, check_site_setup=True)
            risks["r2_with_site_setup"] = sorted(
                round2_findings + site_setup, key=lambda finding: -finding.exposure_eur
            )
        round2_findings = risks["r2_with_site_setup"]

    # ====================================================================== Step 1 · Prices and triage
    st.header("Step 1 · Prices and triage")
    tri = triage(boq, book)
    st.subheader("Where the money is")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated LV value (priced items)", f"€{tri['total_value']:,.0f}")
    c2.metric("Items carrying 80% of the value", f"{len(tri['focus'])} of {len(boq.items)}")
    c3.metric("Items without any price reference", len(tri["unpriced"]))
    own = [t.strip() for t in own_trades.split(",") if t.strip()]
    if ai2:
        spec = [oz for oz, v in ai2.items() if v.get("specialist")]
        spec_value = sum((tri["values_by_oz"][oz].value or 0) for oz in spec if oz in tri["values_by_oz"])
        n_ai = sum(1 for v in ai2.values() if v.get("unit_price_eur"))
        st.info(f"AI step done: {n_ai} prices suggested (labelled 'AI estimate'), {len(spec)} items flagged as "
                f"specialist work outside your trades (≈€{spec_value:,.0f}) → get subcontractor quotes.")
    else:
        llm2 = LLM(provider=provider, api_key=api_key or None, max_tokens=8000)
        ok2, msg2 = llm2.available()
        cols = st.columns([1, 2])
        if cols[0].button("AI: suggest missing prices + flag specialist trades", disabled=not ok2):
            needs = {v.item.oz for v in tri["unpriced"]}
            bar = st.progress(0.0, "Starting …")
            try:
                st.session_state[f"ai2::{name}"] = classify_and_price(
                    boq, llm2, needs, own, progress=lambda f, t: bar.progress(min(f, 1.0), t))
            except Exception as exc:
                st.error(f"AI step failed: {exc}")
            else:
                risks.pop("spec", None)               # rebuilt below with the new classification
                st.rerun()
        cols[1].caption(f"Model: {msg2}. Real prices always win; AI prices are labelled and you can change them."
                        if ok2 else f"Optional – needs a model ({msg2}).")

    with st.expander(f"Check and enter prices ({len(tri['focus'])} focus items, "
                     f"{len(tri['unpriced'])} without price)", expanded=bool(tri["unpriced"]) and len(boq.items) < 400):
        st.caption("Type your own €/unit where a price is missing or wrong. Your price beats every other source.")
        rows = tri["focus"] + tri["unpriced"]
        price_df = pd.DataFrame([{"OZ": v.item.oz, "Short text": v.item.short_text, "Qty": v.item.qty,
                                  "Unit": v.item.unit, "€/unit": v.unit_price, "Value €": v.value,
                                  "Price source": v.source or "missing – please enter",
                                  "Match": v.confidence,
                                  "Trade": ai2.get(v.item.oz, {}).get("trade", ""),
                                  "Specialist": "get quote" if ai2.get(v.item.oz, {}).get("specialist") else ""}
                                 for v in rows])
        edited_prices = st.data_editor(
            price_df, key=f"prices::{name}", hide_index=True, width="stretch",
            disabled=["OZ", "Short text", "Qty", "Unit", "Value €", "Price source", "Match", "Trade", "Specialist"],
            column_config={"€/unit": st.column_config.NumberColumn(min_value=0.0, format="%.2f"),
                           "Value €": st.column_config.NumberColumn(format="€ %.0f"),
                           "Match": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                    help="How sure the price match is")})
        changed = False
        for (_, row), v in zip(edited_prices.iterrows(), rows):
            new = row["€/unit"]
            if pd.notna(new) and (v.unit_price is None or abs(float(new) - v.unit_price) > 1e-9):
                overrides[v.item.oz] = float(new)
                changed = True
        if changed:
            st.rerun()

    # ====================================================================== Step 2 · Checks
    st.header("Step 2 · Checks")
    st.caption("Plain-code checks first, AI last. Approve or dismiss each finding, and change its tag or probability.")

    if ai2 and "spec" not in risks:
        values = {oz: v.value for oz, v in tri["values_by_oz"].items() if v.value}
        risks["spec"] = specialist_risks(boq, ai2, values)
    if risks.get("spec"):
        round_view("Specialist work · get subcontractor quotes (from the AI step)", f"spec::{name}", risks["spec"])
        st.divider()

    round_view("Round 1 · Simple checks", f"r1::{name}", risks["r1"])
    st.divider()
    round_view("Round 2 · Completeness and consistency",
               f"r2::{name}::{check_site_setup}", round2_findings)

    # ---- Round 3 (AI)
    st.divider()
    if risks["r3"] is None:
        st.subheader("Round 3 · AI check (unclear text, missing work)")
        llm = LLM(provider=provider, api_key=api_key or None)
        ok, msg = llm.available()
        st.caption(f"Model: {msg}" + ("" if ok else " – round 3 needs a model. Answers are cached on disk."))
        if st.button("Run round 3", disabled=not ok, type="primary"):
            bar = st.progress(0.0, "Starting …")
            try:
                review = review_items(boq, llm, [t.strip() for t in own_trades.split(",") if t.strip()],
                                      progress=lambda f, t: bar.progress(min(f, 1.0) * 0.7, t))
                missing = find_missing(boq, llm, progress=lambda f, t: bar.progress(0.7 + min(f, 1.0) * 0.3, t))
            except Exception as exc:
                st.error(f"AI check failed: {exc}")
                return
            values = {oz: v.value for oz, v in tri["values_by_oz"].items() if v.value}  # incl. step-1 AI prices
            risks["r3"] = to_risks(boq, review, missing, values, existing=risks["r1"] + round2_findings)
            st.session_state[f"llm_stats::{name}"] = (llm.calls, llm.cache_hits, llm.input_tokens, llm.output_tokens)
            st.rerun()
    else:
        round_view("Round 3 · AI check (unclear text, missing work)", f"r3::{name}", risks["r3"])
        stats = st.session_state.get(f"llm_stats::{name}")
        if stats:
            st.caption(f"AI calls: {stats[0]} new, {stats[1]} from cache · tokens in/out: {stats[2]:,}/{stats[3]:,}")

    active_risks = {**risks, "r2": round2_findings}
    exposure_chart(active_risks)

    # ====================================================================== Step 3 · Bid decision
    bid_section(active_risks, tri["total_value"], boq, LLM(provider=provider, api_key=api_key or None))

    # ====================================================================== Step 4 · Risk report
    st.header("Step 4 · Risk report")
    deadline = st.date_input("Deadline for questions to the client (from the tender letter)", value=None)
    all_risks = (risks.get("spec") or []) + risks["r1"] + round2_findings + (risks["r3"] or [])
    report = build_report(boq, all_risks, st.session_state.get("last_bid"), deadline)
    st.download_button("Download risk report (Excel)", data=report, type="primary",
                       file_name=f"Risk_report_{Path(name).stem}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # ---- Fill the banner at the top now that the bid of this run is known
    with banner_slot:
        summary_banner(active_risks, st.session_state.get("last_bid"))


def bid_section(risks: dict, lv_value: float, boq, llm) -> None:
    """Monte Carlo: chance of winning and expected profit per markup, with what-if sliders."""
    st.header("Step 3 · Bid decision")
    st.caption("Chance of winning vs markup")
    all_risks = (risks.get("spec") or []) + risks["r1"] + risks["r2"] + (risks["r3"] or [])
    priced_in, open_list = open_risks_from(all_risks)

    st.markdown("**Our cost (Zuschlagskalkulation)** – the simulation then chooses risk & profit (W&G)")
    z1, z2, z3 = st.columns(3)
    bgk = z2.number_input("Site overheads BGK (% of direct)", 0.0, 40.0, 10.0, 0.5) / 100
    agk = z3.number_input("Company overheads AGK (% of direct)", 0.0, 30.0, 8.0, 0.5) / 100
    # Without own direct costs: estimate them backwards from the LV value at market prices
    # (market price ≈ direct × (1 + BGK + AGK + W&G), with a typical W&G of 5 %)
    default_direct = (lv_value / (1 + bgk + agk + 0.05)) if lv_value else 100_000.0
    direct = z1.number_input("Direct costs (labour, material, equipment, subcontractors), €",
                             min_value=0.0, value=float(round(default_direct, -2)), step=1000.0,
                             help="Default: estimated backwards from the LV value. Replace with your calculation.")
    cost = direct * (1 + bgk + agk)
    st.caption(f"Direct €{direct:,.0f} + BGK €{direct * bgk:,.0f} + AGK €{direct * agk:,.0f} "
               f"= **our cost €{cost:,.0f}**. Markup below = W&G (risk and profit).")

    c2, c3 = st.columns(2)
    n_comp = c2.slider("Number of competitors", 1, 12, 5)
    rule = c3.selectbox("Award rule", ["lowest", "second_lowest"],
                        format_func=lambda r: "Lowest bid wins (Germany)" if r == "lowest" else "Second lowest wins")
    c4, c5, c6 = st.columns(3)
    comp_markup = c4.slider("Competitors' typical markup", 0.0, 0.15, 0.05, 0.005, format="%.3f")
    spread = c5.slider("Estimating error (how far bids scatter)", 0.01, 0.15, 0.05, 0.005, format="%.3f")
    min_margin = c6.slider("Lowest markup we accept", 0.0, 0.10, 0.01, 0.005, format="%.3f")
    material = st.slider("What-if: material / price level change after bidding", -0.10, 0.30, 0.0, 0.01,
                         format="%.2f", help="Applied to the material share (40%) of the true cost")

    bidders = bidder_section(boq, lv_value, llm, n_comp, comp_markup)
    inp = SimInput(bidders=bidders, cost_estimate=cost, n_competitors=n_comp, competitor_markup_mean=comp_markup,
                   estimating_error_sd=spread, min_margin=min_margin, award_rule=rule,
                   priced_in_eur=priced_in, open_risks=open_list, material_change=material)
    res = simulate(inp)
    s = res.summary(cost, priced_in)

    st.success(f"**Recommended bid: €{s['bid']:,.0f}** (markup {s['markup']:+.1%}) · "
               f"win chance {s['win_prob']:.0%} · expected profit €{s['expected_profit']:,.0f} · "
               f"profit if you win €{s['profit_if_win']:,.0f}")
    st.subheader("What might each competitor bid?")
    st.caption("Dots show median simulated bids. The bars cover the middle 80% of submitted bids.")
    st.pyplot(bid_chart(res.bid_estimates, s["bid"]), width="stretch")
    st.subheader("10,000 simulated tenders")
    st.caption("Each bar counts simulated tenders by the competitor bid we had to beat. "
               "Right of our bid (dark) we win, left of it (light) a competitor is cheaper.")
    st.pyplot(tenders_chart(res.decisive_bid, res.best_bid, rule), width="stretch")
    st.subheader("What we earn when we win")
    st.caption("Profit in the tenders we win at the recommended markup. Red = we won, "
               "but the job costs more than our bid: the winner's curse.")
    st.pyplot(profit_chart(res.best_profit, res.best_wins), width="stretch")
    st.subheader("How the job plays out in won tenders")
    st.caption("Each line is one simulated won tender. It starts at the planned profit (bid minus cost estimate) "
               "and ends at the profit that run really made, after estimating errors and open risks hit. "
               "Red lines end below €0.")
    planned = res.best_bid - cost
    fan = st.empty()
    if st.button("▶ Play simulation live"):
        for k in list(range(10, 300, 15)) + [300]:
            fan.pyplot(paths_chart(res.best_profit, res.best_wins, planned, shown=k), width="stretch")
            time.sleep(0.08)
    else:
        fan.pyplot(paths_chart(res.best_profit, res.best_wins, planned), width="stretch")
    wins = round(s["win_prob"] * inp.runs)
    st.write(f"At €{s['bid']:,.0f}, we won {wins:,} of {inp.runs:,} simulated tenders. "
             f"Of the tested prices above or at our minimum markup, this one gave the highest "
             f"average profit (€{s['expected_profit']:,.0f} per tender).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risks priced in", f"€{priced_in:,.0f}")
    m2.metric("Open risks in simulation", len(open_list))
    m3.metric("Wins that lose money", f"{s['loss_if_win_prob']:.0%}", help="Winner's curse at this markup")
    m4.metric("Near misses (lose by < 1%)", f"{s['near_miss_prob']:.0%}")

    if res.loss_shares:
        st.markdown("**Who wins when we lose at the recommended markup?**")
        if s["win_prob"] == 1:
            st.caption("We won every simulated tender.")
        else:
            for label, share in sorted(res.loss_shares.items(), key=lambda item: -item[1]):
                st.text(f"{label}: {share:.1%} of lost runs")

    x = res.markups * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=res.win_prob * 100, name="Chance of winning (%)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=res.expected_profit, name="Expected profit (€)"), secondary_y=True)
    fig.add_vline(x=s["markup"] * 100, line_dash="dash", annotation_text="recommended")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(title_text="Markup on our cost (%)")
    fig.update_yaxes(title_text="Chance of winning (%)", secondary_y=False)
    fig.update_yaxes(title_text="Expected profit (€)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{inp.runs:,} simulated tenders. Too low: you win, but often lose money (winner's curse). "
               f"Too high: you rarely win. Model: classic bidding theory (Friedman 1956) plus the risks found above.")
    st.session_state["last_bid"] = {**s, "priced_in": priced_in, "open_risks": len(open_list), "cost": cost}


def exposure_chart(risks: dict) -> None:
    """€ at risk left unhandled, after each check. Approving a finding with an action counts as handled."""
    rounds = [("Specialist check", risks.get("spec") or []), ("Round 1", risks.get("r1") or []),
              ("Round 2", risks.get("r2") or []), ("Round 3 (AI)", risks.get("r3") or [])]
    active = [r for _, rs in rounds for r in rs if r.status != "dismissed"]
    start = sum(r.exposure_eur for r in active)
    labels, values, left = ["LV as received"], [start], start
    for label, rs in rounds:
        handled = sum(r.exposure_eur for r in rs if r.status == "approved" and r.tag != "flag")
        left = max(left - handled, 0.0)
        labels.append(f"After {label}")
        values.append(left)

    st.divider()
    st.subheader("€ at risk left unhandled")
    fig = go.Figure(go.Scatter(
        x=labels, y=values, mode="lines+markers+text",
        text=[f"€{v:,.0f}" for v in values], textposition="top center",
        line=dict(color=BLUE, width=3), marker=dict(size=10),
        fill="tozeroy", fillcolor=BLUE_FILL,
    ))
    fig.update_layout(
        template="plotly_white", height=340, margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(title="€", range=[0, max(start * 1.3, 1)]), showlegend=False,
    )
    if start > 0:
        share = 1 - values[-1] / start
        fig.add_annotation(x=labels[-1], y=values[-1], text=f"{share:.0%} handled", showarrow=True,
                           arrowhead=2, ax=0, ay=-50, font=dict(color=BLUE))
    st.plotly_chart(fig, width="stretch")
    st.caption("Approving a finding with an action (ask, price in, document, get quote) counts it as handled. "
               "Dismissed findings are removed from the total.")


if __name__ == "__main__":
    main()