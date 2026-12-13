"""Render an AuditReport as Markdown."""
from __future__ import annotations

from .schemas import AuditReport

DISCLAIMER = "This is an advisory static review, not a guarantee that the model is correct. The uploaded code was not executed."


def safe(text: str) -> str:
    """Text may come from an untrusted upload via the model: disable HTML, links and images outside `code`."""
    def escape(t: str) -> str:
        return t.replace("<", "&lt;").replace(">", "&gt;").replace("[", "\\[")

    parts = text.split("`")
    if "``" in text or len(parts) % 2 == 0:  # unusual backticks: do not trust the code spans
        return escape(text)
    return "`".join(escape(p) if i % 2 == 0 else p for i, p in enumerate(parts))


def _code(text: str) -> str:
    return "`` " + text.replace("`", "'")[:300] + " ``"


def finding_markdown(f) -> str:
    lines = [f"**Evidence** ({f.status}, {f.source})", ""]
    lines += [f"- {safe(e.location)}: {_code(e.snippet)}" for e in f.evidence]
    lines += ["", f"**Why it matters:** {safe(f.why_it_matters)}", "", f"**Recommended fix:** {safe(f.recommended_fix)}"]
    if f.agent_note:
        lines += ["", f"**Note:** {safe(f.agent_note)}"]
    return "\n".join(lines)


def to_markdown(r: AuditReport) -> str:
    mode = {"agent": f"AI agent ({r.model}) with static checks", "static-only": "static checks only",
            "static-fallback": "static checks only (the AI agent failed)"}[r.mode]
    counts = ", ".join(f"{n} {s}" for s, n in r.counts().items() if n) or "none"
    out = [f"# ML audit: {safe(r.filename)}", "", f"**Mode:** {mode}  ", f"**Objective:** {safe(r.ml_objective)}  ", f"**Issues:** {counts}", "",
           "## Executive summary", "", safe(r.executive_summary), "", "## Findings", ""]
    if not r.findings:
        out += ["No issues were found.", ""]
    for i, f in enumerate(r.findings, 1):
        out += [f"### {i}. [{f.severity}] {safe(f.title)}", "", finding_markdown(f), ""]
    out += ["## Limitations", ""] + [f"- {safe(x)}" for x in r.limitations] + [f"- {DISCLAIMER}", "", "## Audit trail", ""]
    out += [f"- `{c.tool}`: {c.outcome}" for c in r.tool_calls]
    return "\n".join(out) + "\n"
