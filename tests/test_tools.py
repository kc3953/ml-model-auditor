"""Deterministic checks: each planted bug is found, and the corrected version is clean."""
import textwrap

import numpy as np
import pandas as pd
import pytest

from auditor.parser import ParsedPipeline, Unit, parse_pipeline
from auditor.tools.common import Context
from auditor.tools.leakage import check_leakage
from auditor.tools.metrics import check_metrics
from auditor.tools.overfitting import check_overfitting, extract_metrics
from auditor.tools.validation import check_validation

HEAD = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import *
from sklearn.metrics import *
df = pd.read_csv("d.csv")
X = df.drop(columns=["y"])
y = df["y"]
"""


def ctx(body, df=None, head=HEAD):
    return Context.build(parse_pipeline("a.py", (head + textwrap.dedent(body)).encode()), df)


def types(result):
    return {f.issue_type for f in result.findings}


SPLIT = "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
FIT = "m = LogisticRegression().fit(X_train, y_train)\n"
SCORE = "print(f1_score(y_test, m.predict(X_test)))\n"


@pytest.mark.parametrize("body, expected", [
    ("X = StandardScaler().fit_transform(X)\n" + SPLIT + FIT + SCORE, "preprocessing_before_split"),
    ("s = StandardScaler()\ns.fit(X)\n" + SPLIT + "X_train = s.transform(X_train)\n" + FIT + SCORE, "preprocessing_before_split"),
    ("X = (X - X.mean()) / X.std()\n" + SPLIT + FIT + SCORE, "preprocessing_before_split"),
    ("X = StandardScaler().fit_transform(X)\nprint(cross_val_score(LogisticRegression(), X, y))", "preprocessing_before_split"),
    ("def prep(d):\n    return StandardScaler().fit_transform(d)\nX = prep(X)\n" + SPLIT + FIT + SCORE, "preprocessing_before_split"),
    ("from sklearn.feature_selection import SelectKBest\nX = SelectKBest(k=5).fit_transform(X, y)\n" + SPLIT + FIT + SCORE, "feature_selection_before_split"),
    ("from imblearn.over_sampling import SMOTE\nX, y = SMOTE().fit_resample(X, y)\n" + SPLIT + FIT + SCORE, "resampling_before_split"),
    (SPLIT + "m = LogisticRegression().fit(X, y)\n" + SCORE, "test_data_in_training"),
    (SPLIT + FIT + "X_test = StandardScaler().fit_transform(X_test)\n" + SCORE, "preprocessing_fit_on_test"),
    (SPLIT + "for c in [0.1, 1, 10]:\n    m = LogisticRegression(C=c).fit(X_train, y_train)\n    " + SCORE, "test_data_in_tuning"),
    ("X = df\n" + SPLIT + FIT + SCORE, "target_leakage"),
    ('df["z"] = df["y"] * 2\nX = df.drop(columns=["y"])\n' + SPLIT + FIT + SCORE, "target_leakage"),
    ('df["nxt"] = df["p"].shift(-1)\nX = df.drop(columns=["y"])\n' + SPLIT + FIT + SCORE, "future_information"),
])
def test_leakage_found(body, expected):
    assert expected in types(check_leakage(ctx(body)))


@pytest.mark.parametrize("body", [
    SPLIT + "s = StandardScaler()\nX_train = s.fit_transform(X_train)\nX_test = s.transform(X_test)\n" + FIT + SCORE,
    SPLIT + "mu = X_train.mean()\nX_train = X_train.fillna(mu)\nX_test = X_test.fillna(mu)\n" + FIT + SCORE,
    "from sklearn.pipeline import make_pipeline\nprint(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X, y))",
    SPLIT + FIT + SCORE + "final = LogisticRegression().fit(X, y)",
    "for tr, te in KFold(5).split(X):\n    s = StandardScaler().fit(X.iloc[tr])\n    m = LogisticRegression().fit(s.transform(X.iloc[tr]), y.iloc[tr])\n    print(f1_score(y.iloc[te], m.predict(s.transform(X.iloc[te]))))",
    'cols = df.columns[1:5]\nX = df[cols]\n' + SPLIT + FIT + SCORE,
])
def test_correct_code_is_not_flagged(body):
    assert types(check_leakage(ctx(body))) == set()


def test_dataset_proxy_is_suspected_not_confirmed():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    df = pd.DataFrame({"a": rng.normal(size=400), "copy": y * 3.0 + rng.normal(0, 0.1, 400), "y": y})
    found = check_leakage(ctx(SPLIT + FIT + SCORE, df)).findings
    assert [(f.issue_type, f.status) for f in found] == [("target_leakage", "suspected")]
    assert "copy" in found[0].title


def test_validation():
    assert types(check_validation(ctx("m = LogisticRegression().fit(X, y)\nprint(accuracy_score(y, m.predict(X)))"))) == {"no_holdout"}
    assert types(check_validation(ctx(SPLIT + FIT + "print(f1_score(y_train, m.predict(X_train)))"))) == {"train_only_evaluation"}
    assert types(check_validation(ctx(SPLIT + FIT + SCORE))) == set()


def test_time_series():
    lag = 'df["lag"] = df["y"].shift(1)\nX = df.drop(columns=["y"])\n'
    assert "random_split_time_series" in types(check_validation(ctx(lag + SPLIT + FIT + SCORE)))
    ordered = SPLIT.replace("(X, y)", "(X, y, shuffle=False)")
    assert types(check_validation(ctx(lag + ordered + FIT + SCORE))) == set()
    assert "inappropriate_cv" in types(check_validation(ctx(lag + "print(cross_val_score(Ridge(), X, y))")))
    assert types(check_validation(ctx(lag + "print(cross_val_score(Ridge(), X, y, cv=TimeSeriesSplit(5)))"))) == set()
    # The agent's hint alone yields a suspicion, never a confirmed finding.
    hinted = check_validation(ctx(SPLIT + FIT + SCORE), is_time_series=True).findings
    assert [f.status for f in hinted] == ["suspected"]


def test_groups():
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(50), 4), "a": 1, "y": [0, 1] * 100})
    assert "group_leakage" in types(check_validation(ctx(SPLIT + FIT + SCORE, df)))


def outputs(text):
    unit = Unit(1, "", output=text)
    return Context.build(ParsedPipeline("a.ipynb", [unit]))


def test_overfitting():
    assert types(check_overfitting(outputs("Train accuracy: 0.99\nTest accuracy: 0.71"))) == {"overfitting"}
    assert types(check_overfitting(outputs("Training RMSE = 1.0\nValidation RMSE = 4.0"))) == {"overfitting"}
    assert types(check_overfitting(outputs("Train accuracy: 85%\nTest accuracy: 83%"))) == set()
    epochs = "\n".join(f"loss: {1 / i:.3f} - val_loss: {v}" for i, v in enumerate([0.6, 0.5, 0.7, 0.9], 1))
    assert types(check_overfitting(outputs(epochs))) == {"overfitting"}


def test_overfitting_reports_missing_evidence():
    r = check_overfitting(outputs("Test accuracy: 0.71"))
    assert not r.findings and "training score" in r.limitations[0]


def test_extract_metrics():
    assert [(s, m, v) for s, m, v, _ in extract_metrics("accuracy on test set: 91.5%\nR2 (train): 0.8")] == [
        ("held-out", "accuracy", 0.915), ("train", "r2", 0.8)]


def test_metrics():
    acc = "print(accuracy_score(y_test, m.predict(X_test)))"
    rare = pd.DataFrame({"a": range(100), "y": [1] * 5 + [0] * 95})
    even = pd.DataFrame({"a": range(100), "y": [0, 1] * 50})
    assert types(check_metrics(ctx(SPLIT + FIT + acc, rare))) == {"accuracy_on_imbalanced"}
    assert types(check_metrics(ctx(SPLIT + FIT + acc, even))) == set()
    unknown = check_metrics(ctx(SPLIT + FIT + acc))
    assert not unknown.findings and "class balance is unknown" in unknown.limitations[0]
    assert types(check_metrics(ctx(SPLIT + FIT))) == {"missing_metrics"}
    assert types(check_metrics(ctx(SPLIT + FIT + "print(r2_score(y_test, m.predict(X_test)))"))) == {"wrong_metric_for_task"}
    assert types(check_metrics(ctx(SPLIT + "m = Ridge().fit(X_train, y_train)\n" + acc))) == {"wrong_metric_for_task"}
    assert types(check_metrics(ctx(SPLIT + FIT + "print(roc_auc_score(y_test, m.predict(X_test)))"))) == {"auc_on_labels"}
    assert types(check_metrics(ctx(SPLIT + FIT + "print(roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]))"))) == set()


def test_tools_do_not_need_scipy(monkeypatch):
    """SciPy is only a dev dependency; a missing import would silently drop findings for real users."""
    import sys
    for name in [m for m in sys.modules if m == "scipy" or m.startswith("scipy.")] + ["scipy", "scipy.stats"]:
        monkeypatch.setitem(sys.modules, name, None)
    y = np.arange(200) + 0.5
    df = pd.DataFrame({"a": np.tile([0, 1], 100), "copy": y ** 3, "y": y})
    assert types(check_leakage(ctx(SPLIT + FIT + SCORE, df))) == {"target_leakage"}
