"""Page 9: generated research report, figures and reproducibility manifest."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, RED, TEST_SUMMARY, fmt, hero, latest, setup,
                    test_summary)

setup("Research Reports")
hero("DOCUMENTATION", "Research Reports",
     "The full PDF/Markdown research report is generated from the same JSON artifacts that " \
     "drive every chart. Nothing on this page is typed in by hand.")

ROOT = Path(__file__).resolve().parents[2]
REPORT_PDF = ROOT / "results" / "reports" / "research_report.pdf"
REPORT_MD = ROOT / "results" / "reports" / "research_report.md"
REPORT_META = ROOT / "results" / "reports" / "report_meta.json"
FIG_DIR = ROOT / "results" / "figures"
doc = latest()
ts = test_summary()

c = st.columns(4)
c[0].metric("Report status", "generated" if REPORT_PDF.exists() else "missing")
c[1].metric("Experiment runs", f"{doc.get('market_making', {}).get('n_runs', 0):,}")
c[2].metric("Tests passed", f"{ts.get('totals', {}).get('passed', '—')}")
c[3].metric("Figures", len(list(FIG_DIR.glob('*.png'))) if FIG_DIR.exists() else 0)

st.markdown("### Download")
left, right = st.columns(2)
with left:
    if REPORT_PDF.exists():
        st.download_button("Download PDF report", REPORT_PDF.read_bytes(),
                           file_name="market_making_lab_report.pdf", mime="application/pdf",
                           width="stretch", type="primary")
    else:
        st.info("Generate it with `python scripts/make_report.py`.")
with right:
    if REPORT_MD.exists():
        st.download_button("Download Markdown report", REPORT_MD.read_text(encoding="utf-8"),
                           file_name="market_making_lab_report.md", mime="text/markdown",
                           width="stretch")
    else:
        st.info("Generate it with `python scripts/make_report.py`.")

if REPORT_PDF.exists():
    st.markdown("### Report contents")
    st.markdown(
        "The generated report contains the research questions, mathematical foundations, "
        "simulator and strategy definitions, the full market-making and execution tables, "
        "the Hawkes and HJB sections, the stress verdict, limitations and references. "
        "It is built by `scripts/make_report.py` from the JSON artifacts; no number is typed "
        "by hand."
    )
    st.info("Download the PDF above, or scroll to the figures and manifest below. "
            "An in-browser preview needs the optional `streamlit[pdf]` component, which is "
            "intentionally not required for the lab to run.")

if REPORT_MD.exists():
    with st.expander("Markdown report", expanded=False):
        st.markdown(REPORT_MD.read_text(encoding="utf-8")[:40_000])

st.markdown("### Figures")
if FIG_DIR.exists():
    figs = sorted(FIG_DIR.glob("*.png"))
    if figs:
        meta = {}
        if REPORT_META.exists():
            try:
                payload = json.loads(REPORT_META.read_text(encoding="utf-8"))
                meta = {f["path"].split("/")[-1]: f for f in payload.get("figures", [])}
            except Exception:
                meta = {}
        cols = st.columns(2)
        for i, f in enumerate(figs):
            info = meta.get(f.name, {})
            with cols[i % 2]:
                st.image(str(f), caption=info.get("title", f.stem.replace("fig_", "").replace("_", " ")),
                         width="stretch")
    else:
        st.info("No figures yet.")
else:
    st.info("No figure directory yet.")

st.markdown("### Reproducibility manifest")
if ts:
    totals = ts.get("totals", {})
    st.markdown(f"**Tests:** {totals.get('passed', 0)} passed, {totals.get('failed', 0)} failed, "
                f"{totals.get('skipped', 0)} skipped in {fmt(ts.get('duration_s'), 2)} s.")
    if ts.get("tests"):
        df = pd.DataFrame(ts["tests"])
        st.dataframe(df[["module", "name", "outcome", "duration_ms"]],
                     width="stretch", hide_index=True, height=300)
else:
    st.info("Run `python scripts/run_tests.py` to produce the test manifest.")

files = [
    ("Market-making grid", "results/tables/mm_runs.parquet"),
    ("Stress runs", "results/tables/stress_runs.parquet"),
    ("Experiment database", "results/lab.sqlite"),
    ("Combined artifact", "results/experiments/latest.json"),
    ("Market-making summary", "results/experiments/mm_latest.json"),
    ("Execution summary", "results/experiments/execution_latest.json"),
    ("Hawkes summary", "results/experiments/hawkes_latest.json"),
    ("Control summary", "results/experiments/control_latest.json"),
    ("Stress summary", "results/experiments/stress_latest.json"),
]
rows = []
for label, rel in files:
    p = ROOT / rel
    rows.append({"Artifact": label, "Path": rel, "Exists": p.exists(),
                 "Size (KB)": round(p.stat().st_size / 1024, 1) if p.exists() else None})
st.dataframe(rows, width="stretch", hide_index=True)

st.markdown("### How to reproduce")
st.code(
    """# from the project root
source .venv/bin/activate
python scripts/run_all.py          # full experiment suite (~1 min)
python scripts/make_report.py      # Markdown + PDF report
python scripts/run_tests.py        # pytest + test manifest
streamlit run app/Home.py          # this dashboard""",
    language="bash",
)

st.markdown("### Honest caveats")
st.markdown(f"""
- These are **simulated** results. The headline market-making grid runs on a synthetic
  event-driven market; the historical adapter is used for calibration and a separate check.
- The maker fee is a **0.2 bps** competitive/institutional assumption. Retail fees are much
  higher and would make short-horizon market making materially worse.
- Queue position, latency and hidden liquidity are simplified. The simulator is a research
  abstraction, not an exchange replica.
- The HJB policy is an explicit Euler approximation on a coarse grid, not an exact solution.
- Best average performance is not best worst-case performance. The stress verdict is the
  relevant summary.
""")
