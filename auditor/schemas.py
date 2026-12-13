"""Pydantic models shared by the tools, the agent and the UI."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["Critical", "High", "Medium", "Low", "Informational"]
Status = Literal["confirmed", "suspected"]
Category = Literal["leakage", "validation", "overfitting", "metrics"]

SEVERITIES: tuple[str, ...] = ("Critical", "High", "Medium", "Low", "Informational")


class Evidence(BaseModel):
    location: str = Field(description='Where it is, e.g. "Cell 4, line 2", "line 12" or "dataset"')
    snippet: str = ""


class Finding(BaseModel):
    """One issue. Tools emit these; the agent may explain them but not rewrite evidence."""

    id: str
    issue_type: str
    category: Category
    title: str
    severity: Severity
    status: Status
    evidence: list[Evidence]
    why_it_matters: str
    recommended_fix: str
    source: Literal["static check", "agent"] = "static check"
    agent_note: str = ""


class ToolResult(BaseModel):
    tool: str
    findings: list[Finding] = []
    facts: list[str] = []
    limitations: list[str] = []


# --- What the LLM must return (OpenAI structured output; every field required) ---


class ToolFindingReview(BaseModel):
    finding_id: str = Field(description="id of a finding returned by a tool in this run")
    verdict: Literal["agree", "dispute"]
    explanation: str = Field(description="Why it matters for THIS pipeline, 1-3 sentences; if disputing, why")
    recommended_fix: str = Field(description="Concrete fix using this pipeline's own variable names")


class AgentFinding(BaseModel):
    category: Category
    title: str
    severity: Severity
    location: str = Field(description='Copied from the source listing, e.g. "Cell 4, line 2" or "line 12"')
    quote: str = Field(description="One exact, unmodified line of the uploaded source that shows the issue")
    explanation: str
    recommended_fix: str


class AgentOutput(BaseModel):
    executive_summary: str = Field(description="2-4 sentences for a data scientist")
    ml_objective: str = Field(description="The pipeline's apparent objective, or 'Not stated'")
    reviews: list[ToolFindingReview]
    additional_findings: list[AgentFinding]
    limitations: list[str]


# --- Final report ---


class ToolCallRecord(BaseModel):
    tool: str
    arguments: dict
    outcome: str


class Usage(BaseModel):
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    estimated_cost_usd: float | None = None


class AuditReport(BaseModel):
    filename: str
    mode: Literal["agent", "static-only", "static-fallback"]
    model: str = ""
    executive_summary: str
    ml_objective: str = "Not stated"
    findings: list[Finding] = []
    limitations: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    usage: Usage = Usage()

    def counts(self) -> dict[str, int]:
        return {s: sum(f.severity == s for f in self.findings) for s in SEVERITIES}
