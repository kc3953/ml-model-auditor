"""Tool 1: data leakage."""
from __future__ import annotations

import pandas as pd

from ..schemas import Evidence, ToolResult
from .common import Context, Findings, base_limitations, ev

WHAT = {
    "preprocess": ("preprocessing_before_split", "{} is fitted before the data is split", "High",
                   "Its statistics include evaluation rows, so the model has indirectly seen the data used to judge it and the score is optimistic."),
    "encode": ("preprocessing_before_split", "{} is fitted before the data is split", "Low",
               "The encoder learns categories that occur only in evaluation rows. The effect is usually small, but unseen categories will break in production."),
    "select": ("feature_selection_before_split", "Feature selection or target encoding ({}) runs before the data is split", "Critical",
               "The step uses the labels of evaluation rows to build features. This can produce strong scores even on pure noise."),
    "resample": ("resampling_before_split", "Resampling ({}) runs before the data is split", "Critical",
                 "Copies or interpolations of the same rows land in both training and evaluation data, so the score partly measures memorisation."),
}
FIX = {
    "preprocess": "Split first, then fit {} on the training rows only. Simplest: put it in a Pipeline with the model so cross-validation refits it per fold.",
    "encode": "Split first and fit {} on the training rows with handle_unknown set, ideally inside a Pipeline.",
    "select": "Move {} inside a Pipeline with the model so it is refitted on the training part of each split.",
    "resample": "Split first and resample only the training rows; in cross-validation use an imblearn Pipeline so {} runs per fold.",
}


def _fix(e) -> str:
    """The same advice, worded for hand-written statistics such as `df.fillna(df.mean())`."""
    return FIX[e.role].format("the statistic" if e.name.startswith("A column statistic") else e.name)


def check_leakage(ctx: Context, target_column: str | None = None) -> ToolResult:
    a, f, limits = ctx.analysis, Findings("leakage"), base_limitations(ctx)
    downstream = [e for e in a.events if e.kind in ("split", "cv") or (e.kind == "fit" and e.role in ("model", "search"))]
    holdout = a.of("split") + a.of("cv")

    for e in a.of("fit"):
        if e.role not in WHAT:
            continue
        users = [d for d in downstream if f"pre:{e.n}" in d.tags]
        issue, title, severity, why = WHAT[e.role]
        sees_all = "full" in e.tags or ("train" in e.tags and e.rows & {"test"})
        if sees_all and users and holdout:
            cut = next((d for d in users if d.kind in ("split", "cv")), users[0])
            f.add(issue, title.format(e.name), severity, "confirmed", [ev(e), ev(cut)], why, _fix(e))
        elif e.rows == {"train"} and any(d.kind == "cv" for d in users):
            cut = next(d for d in users if d.kind == "cv")
            f.add(issue + "_cv", f"{e.name} is fitted on all training rows before cross-validation",
                  "High" if e.role in ("select", "resample") else "Low", "confirmed", [ev(e), ev(cut)],
                  "Each validation fold already influenced this step, so cross-validation scores are optimistic. The held-out test set is unaffected.",
                  _fix(e))
        elif e.rows == {"test"}:
            f.add("preprocessing_fit_on_test", f"{e.name} is fitted on the test set", "Medium", "confirmed", ev(e),
                  "Training and test data end up on different scales, and test statistics leak into the evaluation.",
                  f"Fit {e.name} on the training data, then call only .transform() on the test data.")

    for e in a.model_fits:
        scored = [s for s in a.of("score") if f"fit:{e.n}" in s.tags and s.rows & {"test", "val"}]
        seen = e.rows & {"test", "full"}
        if seen and scored and not e.info.get("cv") and any("test" in s.rows or "full" in e.rows for s in scored):
            f.add("test_data_in_training", f"{e.name} is trained on rows it is later evaluated on", "Critical", "confirmed",
                  [ev(e), ev(scored[0])], "The model is scored on examples it was fitted to, so the result says nothing about new data.",
                  "Fit on the training split only, and refit on all data only after the final evaluation.")

    for e in a.of("watch"):
        if "test" in e.tags and e.info["stops"]:
            f.add("test_data_in_tuning", "The test set is used for early stopping", "High", "confirmed", ev(e),
                  "The number of training rounds is chosen to maximise the test score, so that score is no longer unbiased.",
                  "Carve a validation set out of the training data for early stopping and touch the test set once at the end.")

    for e in a.model_fits:
        loop = next((i for i, kind in reversed(e.loops) if kind != "cv"), None)
        if loop is None or any(kind == "cv" for _, kind in e.loops) or e.rows - {"train"}:
            continue
        hit = next((s for s in a.of("score") if f"fit:{e.n}" in s.tags and "test" in s.rows and loop in [i for i, _ in s.loops]), None)
        if hit and not any(s.info.get("cv") for s in a.of("score")):
            tuning = dict(e.loops)[loop] == "params"
            f.add("test_data_in_tuning", "Hyperparameters appear to be tuned on the test set" if tuning
                  else "Several models are compared on the test set", "High" if tuning else "Low", "suspected", [ev(e), ev(hit)],
                  "Picking the best of many test scores makes the winning score optimistic.",
                  "Choose using cross-validation on the training data, then score only the chosen model on the test set.")

    for i in a.target_issues:
        here = Evidence(location=i["loc"], snippet=i["snippet"])
        status = "suspected" if i["selects"] else "confirmed"
        t, c = i["target"], i["column"]
        origin = [Evidence(location=i["source"]["loc"], snippet=i["source"]["snippet"])] if i["source"] else []
        if i["kind"] == "target_in_features":
            f.add("target_leakage", f"The target column '{t}' is still among the features", "Critical", status, here,
                  "The model can read the answer directly from its inputs.", f"Drop '{t}' from the feature matrix before training.")
        elif i["kind"] == "feature_from_target":
            f.add("target_leakage", f"Feature '{c}' is computed from the target '{t}'", "Critical", status, origin + [here],
                  "The feature encodes the answer and will not be available at prediction time.",
                  f"Remove '{c}', or if it is target encoding compute it inside each training fold only.")
        elif i["kind"] == "target_from_feature":
            f.add("target_leakage", f"Target '{t}' is derived from '{c}', which is still a feature", "Critical", status, origin + [here],
                  "The model only needs to rediscover the labelling rule, so the score is meaningless.",
                  f"Drop '{c}' from the features, along with anything else used to define '{t}'.")
        else:
            f.add("future_information", f"Feature '{c}' uses future values (negative shift)", "Critical", status, origin + [here],
                  "Future values are not available when a real prediction is made.", f"Drop '{c}' or rebuild it from past values only.")

    target = ctx.target(target_column)
    if ctx.df is not None and target:
        _dataset_proxies(ctx.df, target, f, a)
    elif ctx.df is not None:
        limits.append("The target column could not be identified in the CSV, so feature/target correlation was not checked.")
    else:
        limits.append("No dataset was supplied, so features that closely track the target could not be ruled out.")
    return ToolResult(tool="check_leakage", findings=f.items, facts=a.facts(), limitations=limits)


def _dataset_proxies(df: pd.DataFrame, target: str, f: Findings, a) -> None:
    y = df[target]
    codes = y if pd.api.types.is_numeric_dtype(y) else pd.Series(pd.factorize(y)[0], index=y.index).where(y.notna())
    if codes.nunique() < 2 or (not pd.api.types.is_numeric_dtype(y) and codes.nunique() > 2):
        return
    used = [i["column"] for i in a.target_issues]
    dropped = {c for c in df.columns if c in _dropped_columns(a)}
    for col in df.columns:
        if col == target or col in used or col in dropped:
            continue
        x = df[col]
        x = x if pd.api.types.is_numeric_dtype(x) else pd.Series(pd.factorize(x)[0], index=x.index) if x.nunique() == 2 else None
        if x is None or x.nunique() < 2:
            continue
        # Spearman as Pearson on ranks: pandas' own method="spearman" would pull in SciPy.
        both = x.notna() & codes.notna()
        r = abs(x[both].astype(float).rank().corr(codes[both].astype(float).rank()))
        if codes.nunique() == 2:  # rank correlation is capped for a binary target, so use AUC
            auc = _auc(x.astype(float), codes == codes.max())
            strong, shown = max(auc, 1 - auc) >= 0.98, f"single-feature AUC = {max(auc, 1 - auc):.3f}"
        else:
            strong, shown = r >= 0.98, f"|Spearman r| = {r:.3f}"
        if strong:
            f.add("target_leakage", f"Column '{col}' almost perfectly predicts '{target}'", "High", "suspected",
                  Evidence(location=f"dataset column '{col}'", snippet=shown),
                  "A single feature this strong is often recorded after the outcome, or is a copy of it.",
                  f"Check when '{col}' becomes known. If that is after the outcome, drop it and re-evaluate.")


def _dropped_columns(a) -> set[str]:
    out: set[str] = set()
    for v in a.env.values():
        if v.cols and v.cols.dropped and v.rows:
            out |= v.cols.dropped
    return out


def _auc(x: pd.Series, positive: pd.Series) -> float:
    ok = x.notna()
    ranks, pos = x[ok].rank(), positive[ok]
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return 0.5 if not n1 or not n0 else (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
