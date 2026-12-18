"""Streamlit UI. Run with: streamlit run app.py"""
from __future__ import annotations

import os
import threading
from datetime import date
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from auditor.agent import DEFAULT_MODEL, run_audit, run_static
from auditor.parser import UploadError, parse_csv, parse_pipeline
from auditor.report import DISCLAIMER, finding_markdown, safe, to_markdown

EXAMPLES = Path(__file__).parent / "examples"
COLORS = {"Critical": "red", "High": "orange", "Medium": "yellow", "Low": "blue", "Informational": "gray"}


def setting(name: str, default: str = "") -> str:
    """Environment variable first, then Streamlit secrets."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # no secrets.toml
        return default


@st.cache_resource
def daily_counter() -> dict:
    return {"day": date.today(), "used": 0, "lock": threading.Lock()}


def take_shared_audit() -> str | None:
    """Reserve one audit on the app owner's key. Returns a message if the allowance is used up."""
    c = daily_counter()
    with c["lock"]:
        if c["day"] != date.today():
            c["day"], c["used"] = date.today(), 0
        if st.session_state.get("shared_used", 0) >= int(setting("MAX_AUDITS_PER_SESSION", "5")):
            return "You have used this session's free AI audits. Add your own API key in the sidebar, or use static checks."
        if c["used"] >= int(setting("MAX_AUDITS_PER_DAY", "100")):
            return "Today's shared AI allowance is used up. Add your own API key in the sidebar, or use static checks."
        c["used"] += 1
        st.session_state["shared_used"] = st.session_state.get("shared_used", 0) + 1
    return None


def feedback_section() -> None:
    st.divider()
    st.subheader("Was this useful?")
    form_url, repo = setting("FEEDBACK_URL"), setting("REPO_URL").rstrip("/")
    if form_url.startswith("https://"):
        st.link_button("Give feedback (1 minute)", form_url)
    questions = ["Was the application easy to use?", "Were the findings accurate and useful?",
                 "Did the application miss any important issues?", "What would make the product more useful?"]
    with st.expander("Answer four short questions", expanded=not form_url):
        answers = [st.text_input(q, key=f"fb{i}", max_chars=500) for i, q in enumerate(questions)]
        body = "\n\n".join(f"**{q}**\n{a or '(no answer)'}" for q, a in zip(questions, answers))
        if not any(answers):
            st.caption("Your answers stay on this page until you choose to send them.")
        elif repo.startswith("https://github.com/"):
            st.link_button("Open as a GitHub issue", f"{repo}/issues/new?title={quote('Feedback')}&body={quote(body)}")
            st.caption("This opens a pre-filled public issue that you can review before posting.")
        else:
            st.caption("Copy this and send it to whoever shared the app with you:")
            st.code(body, language="markdown")


def show(report) -> None:
    """Short report: the most important fix first, then one expandable line per finding."""
    st.divider()
    st.header("Audit report")
    if report.mode == "static-fallback":
        st.warning(report.limitations[0])
    elif report.mode == "static-only":
        st.info("Static checks only. No AI agent was used for this report.")
    counts = [f"{n} {sev}" for sev, n in report.counts().items() if n]
    total = len(report.findings)
    st.markdown(f"**{total} issue{'s' * (total != 1)} found**" + (f" ({', '.join(counts)})" if counts else ""))

    if report.findings:
        top = report.findings[0]  # findings are ranked by severity, confirmed first
        with st.container(border=True):
            st.badge("Fix this first", icon=":material/priority_high:", color=COLORS[top.severity])
            st.markdown(f"**{safe(top.title)}** ({safe(top.evidence[0].location)})")
            st.markdown(safe(top.recommended_fix))
    else:
        st.success("No issues were found. See the limitations below for what could not be checked.")

    with st.expander("Summary"):
        # st.text avoids rendering model- or upload-supplied markup.
        st.text(report.executive_summary)
        if report.mode == "agent":
            st.caption("Objective")
            st.text(report.ml_objective)

    if report.findings:
        st.subheader("All findings")
        st.caption("Click a finding to see the evidence, why it matters and how to fix it.")
    for f in report.findings:
        with st.expander(f":{COLORS[f.severity]}-badge[{f.severity}] {safe(f.title)} · {f.status}"):
            st.markdown(finding_markdown(f))

    with st.expander(f"Limitations ({len(report.limitations)})"):
        for item in report.limitations:
            st.text("• " + item)
    with st.expander("How the audit ran"):
        for c in report.tool_calls:
            st.text(f"{c.tool}({', '.join(f'{k}={v!r}' for k, v in c.arguments.items())}) → {c.outcome}")
        if report.mode == "agent":
            cost = f", about ${report.usage.estimated_cost_usd:.4f}" if report.usage.estimated_cost_usd is not None else ""
            st.text(f"{report.model}: {report.usage.input_tokens:,} input and {report.usage.output_tokens:,} output tokens, {report.usage.latency_s}s{cost}")
    st.caption(DISCLAIMER)
    st.download_button("Download full report (Markdown)", to_markdown(report), "ml_audit_report.md", "text/markdown")


st.set_page_config(page_title="ML Model Auditor", page_icon="🔎")
st.title("ML Model Auditor")
st.write("Upload a notebook or training script. An AI agent picks the right checks and reports data leakage, weak validation, "
         "overfitting and misleading metrics, with the lines of code behind each finding.")

shared_key = setting("OPENAI_API_KEY")
with st.sidebar:
    st.header("Settings")
    own_key = st.text_input("Your OpenAI API key (optional)", type="password", help="Used only for this session. Never stored or logged.").strip()
    modes = ["AI agent", "Static checks only"]
    mode = st.radio("Audit mode", modes, index=0 if shared_key or own_key else 1,
                    help="Static checks need no key and send nothing to an AI provider, but miss issues that need context.")
    if mode == modes[0] and not (shared_key or own_key):
        st.warning("The AI agent needs an OpenAI API key.")
    st.caption("Uploads are held in memory for your session only. Your code is never executed.")

source = st.radio("What do you want to audit?", ["Built-in example", "My own file"], horizontal=True)
code_file = csv_file = None
if source == "Built-in example":
    example = EXAMPLES / "churn_flawed.ipynb"
    st.info("A customer churn notebook with several deliberate mistakes, plus its dataset. Press the button to audit it.")
    st.download_button("Download the example notebook", example.read_bytes(), example.name)
else:
    code_file = st.file_uploader("Notebook or Python script (max 2 MB)", type=["ipynb", "py"])
    csv_file = st.file_uploader("Dataset, optional (CSV, max 20 MB)", type=["csv"])

if mode == modes[0]:
    st.caption("**Privacy:** in AI agent mode, your code, markdown and text outputs are sent to OpenAI, with a summary of the CSV (column names, "
               "types, counts, class shares; no raw rows, though dates or labels may appear as evidence). Do not upload secrets or confidential work.")

ready = source == "Built-in example" or code_file is not None
if mode == modes[0] and not (shared_key or own_key):
    ready = False
if st.button("Audit ML Pipeline", type="primary", disabled=not ready):
    st.session_state.pop("report", None)
    try:
        if source == "Built-in example":
            name, code, data = example.name, example.read_bytes(), (EXAMPLES / "churn.csv").read_bytes()
        else:
            name, code, data = code_file.name, code_file.getvalue(), csv_file.getvalue() if csv_file else None
        pipeline = parse_pipeline(name, code)
        df, notes = parse_csv(data) if data is not None else (None, [])
        blocked = take_shared_audit() if mode == modes[0] and not own_key else None
        if blocked:
            st.error(blocked)
        else:
            with st.status("Auditing…", expanded=True) as status:
                if mode == modes[0]:
                    report = run_audit(pipeline, df, api_key=own_key or shared_key, model=setting("AUDITOR_MODEL", DEFAULT_MODEL), notes=notes, on_event=st.write)
                else:
                    st.write("Running all four static checks")
                    report = run_static(pipeline, df, notes=notes)
                status.update(label="Audit complete", state="complete", expanded=False)
            st.session_state["report"] = report
    except UploadError as e:
        st.error(str(e))

if "report" in st.session_state:
    show(st.session_state["report"])
feedback_section()
