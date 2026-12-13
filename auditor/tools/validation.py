"""Tool 2: train/test split and validation strategy."""
from __future__ import annotations

import re

import pandas as pd

from ..analysis import TIME_NAME
from ..schemas import Evidence, ToolResult
from .common import Context, Findings, base_limitations, ev

GROUP_NAME = re.compile(r"(^|_)(patient|user|customer|subject|store|device|session|household|account|group)(_?id)?$", re.I)


def check_validation(ctx: Context, is_time_series: bool | None = None) -> ToolResult:
    a, f, limits = ctx.analysis, Findings("validation"), base_limitations(ctx)
    fits, splits, cvs, scores = a.model_fits, a.of("split"), a.of("cv"), a.of("score")
    if not fits:
        limits.append("No model training call was recognised, so the validation strategy could not be assessed.")
        return ToolResult(tool="check_validation", facts=a.facts(), limitations=limits)

    if not splits and not cvs and not any(s.rows & {"test", "val"} for s in scores) \
            and not any(e.rows == {"train"} for e in fits):
        seen = [s for s in scores if s.rows]
        f.add("no_holdout", "The model is evaluated on its own training data" if seen else "There is no train/test split or cross-validation",
              "High", "confirmed", [ev(fits[0]), *[ev(s) for s in seen[:1]]],
              "Without held-out data nothing measures how the model performs on new examples.",
              "Hold out a test set with train_test_split (or a time-based cut) and use cross-validation on the rest.")
    elif scores and all(s.rows == {"train"} or (s.rows == {"full"} and not s.info.get("cv")) for s in scores):
        f.add("train_only_evaluation", "Metrics are computed only on training data", "High", "confirmed", [ev(s) for s in scores[:2]],
              "A model can score perfectly on rows it has memorised; this does not estimate real performance.",
              "Compute the same metrics on the held-out test set.")

    _time_order(ctx, f, is_time_series, limits)
    _groups(ctx, f)
    if any(not s.rows for s in scores):
        limits.append("Some metrics use data whose origin could not be traced statically.")
    return ToolResult(tool="check_validation", findings=f.items, facts=a.facts(), limitations=limits)


def _time_order(ctx: Context, f: Findings, hint: bool | None, limits: list[str]) -> None:
    a = ctx.analysis
    signals = a.of("time")
    evidence = [ev(s) for s in signals]
    if ctx.df is not None:
        for c in ctx.df.columns:
            x = ctx.df[c].dropna()
            if TIME_NAME.search(c) and not pd.api.types.is_numeric_dtype(x) and len(x):
                if pd.to_datetime(x.head(200), errors="coerce", format="mixed").notna().mean() > 0.9:
                    evidence.append(Evidence(location=f"dataset column '{c}'", snippet=f"dates from {x.iloc[0]} to {x.iloc[-1]}"))
    strong = any(s.info["strong"] for s in signals)
    if hint is False and not strong:
        return
    if not evidence and not hint:
        return
    status, severity = ("confirmed", "High") if strong else ("suspected", "High" if hint else "Medium")
    why = "Random splitting lets the model train on later observations and predict earlier ones, which is impossible in production."
    for s in a.of("split"):
        if s.info["random"]:
            f.add("random_split_time_series", "Time-ordered data is split at random", severity, status, [ev(s), *evidence[:2]], why,
                  "Sort by time and cut at a date (train_test_split(..., shuffle=False) after sorting), or use TimeSeriesSplit.")
    for c in a.of("cv"):
        if c.info["splitter"] not in ("TimeSeriesSplit", "PredefinedSplit"):
            f.add("inappropriate_cv", "Cross-validation ignores time order", severity, status, [ev(c), *evidence[:2]], why,
                  "Pass cv=TimeSeriesSplit(n_splits=5) on time-sorted data.")


def _groups(ctx: Context, f: Findings) -> None:
    a, df = ctx.analysis, ctx.df
    if df is None or any("Group" in c.info["splitter"] for c in a.of("cv")):
        return
    cut = next((e for e in a.events if (e.kind == "split" and e.info["random"]) or e.kind == "cv"), None)
    for c in df.columns:
        if cut and GROUP_NAME.search(c) and 1 < df[c].nunique() < 0.8 * len(df) and df[c].nunique() > 20:
            f.add("group_leakage", f"Rows from the same '{c}' can fall in both train and test", "High", "suspected",
                  [ev(cut), Evidence(location=f"dataset column '{c}'", snippet=f"{df[c].nunique():,} distinct values in {len(df):,} rows")],
                  "The model may recognise the entity instead of learning a general pattern.",
                  f"Split by group: GroupShuffleSplit or GroupKFold with groups=df['{c}'].")
