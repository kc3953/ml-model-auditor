"""Helpers shared by the diagnostic tools."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..analysis import Analysis
from ..parser import ParsedPipeline
from ..schemas import Evidence, Finding


@dataclass
class Context:
    """Everything a tool may look at. Built once per audit."""

    pipeline: ParsedPipeline
    analysis: Analysis
    df: pd.DataFrame | None = None

    @classmethod
    def build(cls, pipeline: ParsedPipeline, df: pd.DataFrame | None = None) -> "Context":
        return cls(pipeline, Analysis(pipeline), df)

    def target(self, override: str | None = None) -> str | None:
        """Target column: the agent's choice if it exists in the data, else the one found in code."""
        known = [override, *self.analysis.targets]
        cols = set(self.df.columns) if self.df is not None else None
        return next((t for t in known if t and (cols is None or t in cols)), None)


class Findings:
    """Collects findings with stable ids and drops repeats of the same issue on the same line."""

    def __init__(self, category: str):
        self.category, self.items, self._seen = category, [], set()

    def add(self, issue_type, title, severity, status, evidence, why, fix) -> None:
        evidence = [evidence] if isinstance(evidence, Evidence) else list(evidence)
        key = (issue_type, evidence[0].location)
        if key in self._seen:
            return
        self._seen.add(key)
        self.items.append(Finding(
            id=f"{self.category}-{len(self.items) + 1}", issue_type=issue_type, category=self.category, title=title,
            severity=severity, status=status, evidence=evidence, why_it_matters=why, recommended_fix=fix))


def ev(e) -> Evidence:
    return Evidence(location=e.loc, snippet=e.snippet)


BASE_LIMITS = {
    "incomplete": "The file was too large or deeply nested to analyse fully; some code was not checked.",
    "torch": "PyTorch training loops are outside the static checks; only the agent's reading covers them.",
}


def base_limitations(ctx: Context) -> list[str]:
    out = []
    if ctx.analysis.incomplete:
        out.append(BASE_LIMITS["incomplete"])
    if "torch" in ctx.analysis.imports:
        out.append(BASE_LIMITS["torch"])
    return out
