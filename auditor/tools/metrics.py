"""Tool 4: evaluation metrics."""
from __future__ import annotations

import re

from ..analysis import CLASSIFICATION_METRICS, REGRESSION_METRICS
from ..schemas import Evidence, ToolResult
from .common import Context, Findings, base_limitations, ev

IMBALANCE = 0.20  # minority share below which accuracy alone is misleading
PROB_OK = {"brier_score_loss", "log_loss"}
# Printed by value_counts(): "0    950" / "1    50"
COUNT_ROW = re.compile(r"^\s*(?:[\w.-]+)\s+(\d+(?:\.\d+)?)\s*$")


def check_metrics(ctx: Context, target_column: str | None = None) -> ToolResult:
    a, f, limits = ctx.analysis, Findings("metrics"), base_limitations(ctx)
    scores = a.of("score")
    names = {s.name for s in scores}
    task = a.task(a.model_classes)
    facts = [f"Task: {task}", f"Metrics used: {', '.join(sorted(names)) or 'none found'}"]
    if not a.model_fits:
        limits.append("No model training call was recognised, so metrics could not be assessed.")
        return ToolResult(tool="check_metrics", facts=facts, limitations=limits)
    if not scores:
        f.add("missing_metrics", "The model is trained but never evaluated", "Medium", "confirmed", ev(a.model_fits[-1]),
              "Without a metric there is no evidence that the model works.",
              "Score held-out data with " + ("mean_absolute_error and r2_score." if task == "regression" else "classification_report and a ranking metric such as ROC AUC."))
        return ToolResult(tool="check_metrics", findings=f.items, facts=facts, limitations=limits)

    wrong = REGRESSION_METRICS if task == "classification" else CLASSIFICATION_METRICS if task == "regression" else set()
    for s in scores:
        if s.name in wrong - PROB_OK:
            f.add("wrong_metric_for_task", f"{s.name} is not a {task} metric", "High", "confirmed", [ev(s), ev(a.model_fits[0])],
                  f"The fitted model is a {task} model, so this number does not describe its quality.",
                  "Use " + ("F1, precision/recall or ROC AUC." if task == "classification" else "MAE, RMSE or R²."))
        if s.name in {"roc_auc_score", "average_precision_score"} and "pred" in s.tags and "proba" not in s.tags:
            f.add("auc_on_labels", f"{s.name} is computed from hard class labels", "Medium", "confirmed", ev(s),
                  "Ranking metrics need scores. With 0/1 labels the curve has a single point and the value is usually too low.",
                  "Pass model.predict_proba(X_test)[:, 1] instead of model.predict(X_test).")

    if task != "regression" and names & {"accuracy_score"} and names <= {"accuracy_score", "loss"}:
        _accuracy_only(ctx, f, facts, limits, scores, target_column)
    return ToolResult(tool="check_metrics", findings=f.items, facts=facts, limitations=limits)


def _accuracy_only(ctx, f, facts, limits, scores, target_column) -> None:
    a, df, target = ctx.analysis, ctx.df, ctx.target(target_column)
    proof = None
    known_balanced = False
    if df is not None and target and df[target].nunique() <= 20:
        share = df[target].value_counts(normalize=True)
        facts.append(f"Class shares of '{target}': " + ", ".join(f"{k}={v:.1%}" for k, v in share.items()))
        known_balanced = share.min() >= IMBALANCE
        if share.min() < IMBALANCE:
            proof = Evidence(location=f"dataset column '{target}'", snippet=f"smallest class is {share.min():.1%}; always predicting the largest class scores {share.max():.1%}")
    if not proof and not known_balanced:
        proof = _counts_in_output(ctx)
    if not proof and a.of("imbalance"):
        e = a.of("imbalance")[0]
        weights = [float(x) for x in re.findall(r"\d*\.\d+", e.name)]
        if weights and (min(weights) < IMBALANCE or max(weights) > 1 - IMBALANCE):
            proof = ev(e)
    acc = next(s for s in scores if s.name == "accuracy_score")
    why = "On imbalanced data a model that ignores the rare class still gets high accuracy, so this number can hide total failure."
    fix = "Report precision, recall and F1 for the minority class plus PR AUC, and compare with a DummyClassifier baseline."
    if proof:
        f.add("accuracy_on_imbalanced", "Accuracy is the only metric on imbalanced classes", "High", "confirmed", [ev(acc), proof], why, fix)
        return
    hint = re.search(r"class_weight|scale_pos_weight|SMOTE|RandomUnderSampler|RandomOverSampler|imbalanced", ctx.pipeline.code)
    if hint and not known_balanced:
        f.add("accuracy_on_imbalanced", "Accuracy is the only metric and the classes look imbalanced", "Medium", "suspected",
              [ev(acc), Evidence(location="source code", snippet=hint[0])], why, fix)
    elif not known_balanced:
        limits.append("Accuracy is the only metric, but class balance is unknown. If one class is rare, add recall, F1 or PR AUC.")


def _counts_in_output(ctx: Context) -> Evidence | None:
    for u in ctx.pipeline.units:
        if "value_counts" not in u.source or not u.output:
            continue
        rows = [(float(m[1]), line.strip()) for line in u.output.splitlines() if (m := COUNT_ROW.match(line))]
        total = sum(v for v, _ in rows)
        if 2 <= len(rows) <= 20 and total and min(v for v, _ in rows) / total < IMBALANCE:
            return Evidence(location=f"Cell {u.cell} output", snippet="; ".join(t for _, t in rows[:6]))
    return None
