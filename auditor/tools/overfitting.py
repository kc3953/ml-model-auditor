"""Tool 3: overfitting, read from metrics the notebook already printed."""
from __future__ import annotations

import re

from ..schemas import Evidence, ToolResult
from .common import Context, Findings, base_limitations

NUM = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*(%?)"
METRIC = r"(accuracy|acc|f1|auc|roc[ _-]?auc|precision|recall|r2|r\^2|r²|score|rmse|mse|mae|mape|log[ _]?loss|loss|error)"
SPLIT = r"(training|train|validation|valid|val|testing|test|hold-?out|cv)"
PATTERNS = [
    re.compile(rf"\b{SPLIT}\b[ _-]*(?:set|data)?[ _-]*{METRIC}\b[^\d\n-]{{0,12}}{NUM}", re.I),
    re.compile(rf"\b{METRIC}\b[ _]*(?:\(|on |for )?\s*(?:the )?{SPLIT}\b[^\d\n-]{{0,12}}{NUM}", re.I),
]
LOWER_IS_BETTER = {"rmse", "mse", "mae", "mape", "loss", "logloss", "error"}
KERAS = re.compile(r"\b(val_)?(loss|accuracy|acc|auc|mae|mse)\s*:\s*(\d+(?:\.\d+)?(?:e-?\d+)?)", re.I)


def extract_metrics(text: str) -> list[tuple[str, str, float, str]]:
    """(split, metric, value, line) for lines such as 'Train accuracy: 0.99'."""
    out = []
    for line in text.splitlines():
        if len(line) > 500:
            continue
        for i, p in enumerate(PATTERNS):
            for m in p.finditer(line):
                split, metric = (m[1], m[2]) if i == 0 else (m[2], m[1])
                side = "train" if split.lower().startswith("train") else "held-out"
                metric = re.sub(r"[ _-]", "", metric.lower()).replace("r^2", "r2").replace("r²", "r2").replace("rocauc", "auc")
                metric = "accuracy" if metric == "acc" else metric
                value = float(m[3]) / (100 if m[4] else 1)
                out.append((side, metric, value, line.strip()))
    return out


def _epochs(text: str) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {}
    for line in text.splitlines():
        if "val_" in line:
            for val, name, num in KERAS.findall(line):
                series.setdefault((val + name).lower(), []).append(float(num))
    return series


def check_overfitting(ctx: Context) -> ToolResult:
    f, limits, facts = Findings("overfitting"), base_limitations(ctx), []
    train: dict[str, tuple[float, Evidence]] = {}
    pairs = 0
    for u in ctx.pipeline.units:
        loc = f"Cell {u.cell} output"
        for side, metric, value, line in extract_metrics(u.output):
            facts.append(f"{loc}: {side} {metric} = {value:g}")
            if side == "train":
                train[metric] = (value, Evidence(location=loc, snippet=line))
            elif metric in train:
                pairs += 1
                _gap(f, metric, train[metric], value, Evidence(location=loc, snippet=line))
        s = _epochs(u.output)
        v = s.get("val_loss", [])
        if len(v) >= 3:
            pairs += 1
            facts.append(f"{loc}: val_loss best {min(v):g}, final {v[-1]:g} over {len(v)} epochs")
            if v[-1] > 1.15 * min(v) and s.get("loss") and s["loss"][-1] < s["loss"][v.index(min(v))]:
                f.add("overfitting", "Validation loss rises while training loss keeps falling", "Medium", "confirmed",
                      Evidence(location=loc, snippet=f"val_loss best {min(v):g} at epoch {v.index(min(v)) + 1}, final {v[-1]:g}"),
                      "The later epochs fit noise in the training data.",
                      "Add EarlyStopping(restore_best_weights=True) and consider dropout or weight decay.")
    if not pairs:
        has_holdout = any(side == "held-out" for side, *_ in _all_metrics(ctx))
        missing = "a training score" if has_holdout else "a held-out score" if train else "labelled training and held-out scores"
        limits.append(f"Overfitting could not be measured: the saved outputs do not show {missing}. "
                      "Print the same metric for the training and held-out data to enable this check.")
    return ToolResult(tool="check_overfitting", findings=f.items, facts=facts[:40], limitations=limits)


def _all_metrics(ctx: Context):
    return [m for u in ctx.pipeline.units for m in extract_metrics(u.output)]


def _gap(f: Findings, metric: str, train: tuple[float, Evidence], held: float, where: Evidence) -> None:
    value, train_ev = train
    if metric in LOWER_IS_BETTER:
        if value < 0 or held <= 0:
            return
        ratio = held / value if value else float("inf")
        severity = "High" if ratio >= 3 else "Medium" if ratio >= 1.5 else None
        shown = f"{metric} is {held:g} on held-out data versus {value:g} in training"
    else:
        gap = value - held
        severity = "High" if gap >= 0.2 else "Medium" if gap >= 0.1 else None
        shown = f"{metric} falls from {value:g} in training to {held:g} on held-out data"
    if severity:
        f.add("overfitting", f"Large generalisation gap: {shown}", severity, "confirmed", [where, train_ev],
              "The model has learned details of the training set that do not carry over to new data.",
              "Reduce capacity (e.g. max_depth, min_samples_leaf, stronger regularisation), add data, or use early stopping; "
              "then confirm with a learning curve.")
