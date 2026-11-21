import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from filelock import FileLock

from core.competitors import COLUMNS, TEXT, features, history_rules, resolve, validate

FILE = Path(__file__).resolve().parents[1] / "data" / "competitors.json"
EXAMPLE = """tender,region,bidder,bid_eur,winner
School-01,Rosenheim,Müller Bau,970000,yes
School-01,Rosenheim,Schmidt GmbH,1030000,no
School-02,Rosenheim,Müller Bau,1940000,yes
School-02,Rosenheim,Schmidt GmbH,2060000,no
"""
PROMPT = """Convert estimator observations to draft bidder rules. Return {"rules":[...]}.
One object per bidder and condition. Supported columns: """ + ", ".join(COLUMNS) + """.
Use only applicable keys. region, trade, building_type and material are text;
material must be Holz, Beton, Stahl, Glas or Ziegel. value_from is inclusive, value_below exclusive (EUR).
min_share_pct is the share of items mentioning the material. markup_shift_pp shifts the typical
markup in percentage points. market_gap_pct scales the bid relative to the market. markup_sd_pp is spread.
bid_probability_pct is participation, never win rate. Keep comparisons to our bid in evidence for
manual review; there is no historical own-bid benchmark here. An aggressive bidder can be given an
illustrative negative shift; mark any assumed number explicitly in evidence. Quote the observation.
All percentages use percentage units. Leave unknown fields null."""


def saved():
    return validate(json.loads(FILE.read_text(encoding="utf-8"))) if FILE.exists() else []


def save(rows, baseline):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(FILE) + ".lock", timeout=5):
        if saved() != baseline:
            raise ValueError("Profiles changed in another session. Reload approved profiles before saving.")
        with tempfile.NamedTemporaryFile(dir=FILE.parent, delete=False, mode="w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        try:
            os.replace(f.name, FILE)
        finally:
            Path(f.name).unlink(missing_ok=True)


def reset(rows, baseline):
    st.session_state.profile_draft = rows
    st.session_state.profile_baseline = baseline
    st.session_state.profile_revision = st.session_state.get("profile_revision", 0) + 1


def bidder_section(boq, value, llm, count, mean):
    approved = saved()
    if "profile_draft" not in st.session_state:
        reset(approved, approved)
    with st.expander("Competitors · observations and tender history"):
        region = st.text_input("Project region", key=f"region::{boq.source_file}")
        building = st.text_input("Building type", key=f"building::{boq.source_file}")
        project = features(boq, value, region, building)
        st.caption(f"Estimated LV value €{value:,.0f}. Trade filters match LV section titles. "
                   "Material share is the percentage of items mentioning the material.")
        note = st.text_area("Estimator observation", placeholder="Müller Bau bids aggressively in Rosenheim.")
        upload = st.file_uploader("Past tender results (CSV)", type="csv")
        st.download_button("Download example CSV", EXAMPLE, "tender_history.csv", "text/csv")
        st.caption("Use comparable bids for the same scope, currency and tax basis. Each bidder’s price "
                   "is compared with the median submitted price on that tender, then summarized by region. "
                   "Winner counts are descriptive. Missing rows give no evidence of non-participation.")
        st.caption("Review assumptions below. Blank conditions match all projects. For overlapping rules, "
                   "the last matching nonblank value wins for each field. A −2 markup shift turns 5% into 3%. "
                   "A −2 market gap multiplies the resulting bid by 0.98. Blank participation defaults to 100%.")
        config = {k: st.column_config.TextColumn(k) if k in TEXT else st.column_config.NumberColumn(k)
                  for k in COLUMNS}
        table = pd.DataFrame(st.session_state.profile_draft, columns=COLUMNS)
        for k in COLUMNS:
            table[k] = table[k].astype("string" if k in TEXT else "float64")
        edited = st.data_editor(table, num_rows="dynamic", column_config=config, hide_index=True,
                                key=f"bidder_rules_{st.session_state.profile_revision}")
        rows = edited.astype(object).where(edited.notna(), None).to_dict("records")
        interpret = st.button("Interpret observation with AI", disabled=not note.strip())
        historical = st.button("Summarize historical bids", disabled=upload is None)
        try:
            if interpret or historical:
                if interpret:
                    draft = llm.ask_json(PROMPT, note)
                    if not isinstance(draft, dict) or not isinstance(draft.get("rules"), list) or not draft["rules"]:
                        raise ValueError("The model did not return any rules.")
                    extra = validate(draft["rules"])
                    for r in extra:
                        r["evidence"] = note + " | " + r["evidence"]
                else:
                    extra = history_rules(upload.getvalue().decode("utf-8-sig"))
                reset(rows + extra, st.session_state.profile_baseline)
                st.rerun()
            if st.button("Approve and save table"):
                cleaned = validate(rows)
                save(cleaned, st.session_state.profile_baseline)
                reset(cleaned, cleaned)
                st.rerun()
        except Exception as exc:
            st.error(f"Could not apply changes: {exc}")
        if st.button("Discard edits and reload approved profiles"):
            reset(approved, approved)
            st.rerun()
        names = list({r["name"].casefold(): r["name"] for r in approved}.values())
        selected = st.multiselect("Approved bidders in this tender", names, max_selections=count,
                                  key=f"field::{boq.source_file}::{count}")
        bidders = resolve(approved, project, selected, mean, .02)
        if bidders:
            st.table(pd.DataFrame([(n, round(100*m, 2), round(100*s, 2), round(100*p, 2), round(100*g, 2))
                                   for n, m, s, p, g in bidders],
                                  columns=["Bidder","Markup %","Spread (pp)","Participation %","Market gap %"]))
            st.caption(f"{count - len(bidders)} remaining places use generic competitors.")
        return bidders
