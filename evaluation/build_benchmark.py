"""Build the benchmark files. Notebook outputs are real: our own trusted cells are run here and stdout is saved.

Needs scikit-learn (requirements-dev.txt). The auditor itself never executes code.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES, CASES = ROOT / "examples", ROOT / "evaluation" / "cases"


def notebook(path: Path, cells: list[tuple[str, str]], data: dict[str, pd.DataFrame]) -> None:
    nb, scope, n = nbf.v4.new_notebook(), {"__name__": "__main__"}, 0
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for name, df in data.items():
                df.to_csv(name, index=False)
            for i, (kind, src) in enumerate(cells):
                src = src.strip("\n")
                if kind == "md":
                    cell = nbf.v4.new_markdown_cell(src)
                else:
                    n += 1
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(compile(src, f"{path.name}:{i + 1}", "exec"), scope)  # trusted: defined below
                    out = [nbf.v4.new_output("stream", name="stdout", text=buf.getvalue())] if buf.getvalue() else []
                    cell = nbf.v4.new_code_cell(src, execution_count=n, outputs=out)
                cell["id"] = f"cell-{i + 1}"
                nb.cells.append(cell)
        finally:
            os.chdir(cwd)
    nbf.write(nb, path)


def churn(rng, n=1500) -> pd.DataFrame:
    tenure, charges, tickets = rng.integers(1, 72, n), rng.normal(65, 20, n).clip(15, 130).round(2), rng.poisson(1.2, n)
    p = 1 / (1 + np.exp(4.1 + 0.04 * tenure - 0.015 * charges - 0.6 * tickets))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"tenure_months": tenure, "monthly_charges": charges, "support_tickets": tickets,
                       "contract_type": rng.choice([0, 1, 2], n), "age": rng.integers(18, 80, n), "churned": y})
    df.loc[rng.random(n) < 0.05, "monthly_charges"] = np.nan
    return df


def main() -> None:
    EXAMPLES.mkdir(exist_ok=True)
    CASES.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)

    # ---- Built-in demo: several issues at once ----
    df = churn(rng)
    df["retention_call_made"] = np.where(df.churned == 1, rng.random(len(df)) < 0.995, rng.random(len(df)) < 0.005).astype(int)
    df.to_csv(EXAMPLES / "churn.csv", index=False)
    notebook(EXAMPLES / "churn_flawed.ipynb", [
        ("md", "# Predicting customer churn\nGoal: find the few customers who are about to leave, so the retention team can contact them first."),
        ("code", "import pandas as pd\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler"),
        ("code", 'df = pd.read_csv("churn.csv")\nprint(df["churned"].value_counts())'),
        ("code", 'df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].mean())\nX = df.drop(columns=["churned"])\ny = df["churned"]'),
        ("code", "scaler = StandardScaler()\nX_scaled = scaler.fit_transform(X)"),
        ("code", "X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)"),
        ("code", "model = RandomForestClassifier(n_estimators=200, random_state=42)\nmodel.fit(X_train, y_train)"),
        ("code", 'print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")'),
        ("md", "Accuracy is excellent, so the model is ready to ship."),
    ], {"churn.csv": df})

    # ---- 1. Preprocessing before the split ----
    notebook(CASES / "01_preprocessing_leak.ipynb", [
        ("md", "# Tumour classification"),
        ("code", "from sklearn.datasets import load_breast_cancer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import classification_report\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler"),
        ("code", "X, y = load_breast_cancer(return_X_y=True)\nX = StandardScaler().fit_transform(X)"),
        ("code", "X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)\nclf = LogisticRegression(max_iter=1000).fit(X_train, y_train)\nprint(classification_report(y_test, clf.predict(X_test)))"),
    ], {})

    # ---- 2. Target leakage through a derived feature ----
    loans = pd.DataFrame({"income": rng.normal(60, 15, 1200).round(1), "loan_amount": rng.normal(20, 6, 1200).round(1),
                          "credit_years": rng.integers(0, 30, 1200), "days_late": rng.poisson(20, 1200)})
    loans["defaulted"] = (loans.days_late + rng.normal(0, 4, 1200) > 22).astype(int)
    loans.to_csv(CASES / "02_target_leak.csv", index=False)
    notebook(CASES / "02_target_leak.ipynb", [
        ("md", "# Loan default model"),
        ("code", "import pandas as pd\nfrom sklearn.ensemble import GradientBoostingClassifier\nfrom sklearn.metrics import f1_score, roc_auc_score\nfrom sklearn.model_selection import train_test_split"),
        ("code", 'loans = pd.read_csv("02_target_leak.csv")\nloans["loss_flag"] = loans["loan_amount"] * loans["defaulted"]'),
        ("code", 'features = [c for c in loans.columns if c != "defaulted"]\nX_tr, X_te, y_tr, y_te = train_test_split(loans[features], loans["defaulted"], stratify=loans["defaulted"], random_state=1)'),
        ("code", 'gbm = GradientBoostingClassifier(random_state=1).fit(X_tr, y_tr)\nprint("F1:", round(f1_score(y_te, gbm.predict(X_te)), 3))\nprint("AUC:", round(roc_auc_score(y_te, gbm.predict_proba(X_te)[:, 1]), 3))'),
    ], {"02_target_leak.csv": loans})

    # ---- 3. Random split of a time series ----
    days = pd.date_range("2022-01-01", periods=900, freq="D")
    sales = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "promo": rng.integers(0, 2, 900)})
    sales["units"] = (200 + 0.2 * np.arange(900) + 30 * np.sin(np.arange(900) * 2 * np.pi / 7) + 25 * sales.promo + rng.normal(0, 10, 900)).round(0)
    sales.to_csv(CASES / "03_time_series.csv", index=False)
    notebook(CASES / "03_time_series.ipynb", [
        ("md", "# Forecast next-day unit sales"),
        ("code", "import pandas as pd\nfrom sklearn.ensemble import RandomForestRegressor\nfrom sklearn.metrics import mean_absolute_error\nfrom sklearn.model_selection import train_test_split"),
        ("code", 'sales = pd.read_csv("03_time_series.csv", parse_dates=["date"])\nsales["lag_1"] = sales["units"].shift(1)\nsales["lag_7"] = sales["units"].shift(7)\nsales = sales.dropna()'),
        ("code", 'X = sales[["promo", "lag_1", "lag_7"]]\ny = sales["units"]\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)'),
        ("code", 'rf = RandomForestRegressor(min_samples_leaf=10, random_state=0).fit(X_train, y_train)\nprint("MAE:", round(mean_absolute_error(y_test, rf.predict(X_test)), 2))'),
    ], {"03_time_series.csv": sales})

    # ---- 4. Overfitting visible in outputs ----
    notebook(CASES / "04_overfitting.ipynb", [
        ("md", "# Noisy classification with a decision tree"),
        ("code", "from sklearn.datasets import make_classification\nfrom sklearn.metrics import f1_score\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.tree import DecisionTreeClassifier"),
        ("code", "X, y = make_classification(n_samples=600, n_features=30, n_informative=4, flip_y=0.25, random_state=3)\nX_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=3)"),
        ("code", 'tree = DecisionTreeClassifier(random_state=3).fit(X_train, y_train)\nprint(f"Train F1: {f1_score(y_train, tree.predict(X_train)):.3f}")\nprint(f"Test F1: {f1_score(y_test, tree.predict(X_test)):.3f}")'),
    ], {})

    # ---- 5. Accuracy only, rare class ----
    notebook(CASES / "05_accuracy_imbalanced.ipynb", [
        ("md", "# Fraud detection\nWe need to catch fraudulent transactions."),
        ("code", "import pandas as pd\nfrom sklearn.datasets import make_classification\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import train_test_split"),
        ("code", "X, y = make_classification(n_samples=5000, weights=[0.97], flip_y=0.01, random_state=5)\nprint(pd.Series(y).value_counts())"),
        ("code", 'X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=5)\nclf = LogisticRegression(max_iter=1000).fit(X_train, y_train)\nprint("Accuracy:", round(clf.score(X_test, y_test), 3))'),
    ], {})

    # ---- 6. Sound pipeline ----
    clean = churn(rng)
    clean.to_csv(CASES / "06_sound.csv", index=False)
    notebook(CASES / "06_sound.ipynb", [
        ("md", "# Churn model\nGoal: rank customers by churn risk. Features are all known at the start of the month being predicted."),
        ("code", "import pandas as pd\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import average_precision_score, classification_report, roc_auc_score\nfrom sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler"),
        ("code", 'df = pd.read_csv("06_sound.csv")\nX, y = df.drop(columns=["churned"]), df["churned"]\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)'),
        ("code", 'model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced"))\ncv = StratifiedKFold(5, shuffle=True, random_state=42)\nscores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")\nprint(f"CV AUC: {scores.mean():.3f} +/- {scores.std():.3f}")'),
        ("code", 'model.fit(X_train, y_train)\nproba = model.predict_proba(X_test)[:, 1]\nprint(f"Train AUC: {roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]):.3f}")\nprint(f"Test AUC: {roc_auc_score(y_test, proba):.3f}")\nprint(f"Test PR AUC: {average_precision_score(y_test, proba):.3f}")\nprint(classification_report(y_test, model.predict(X_test)))'),
    ], {"06_sound.csv": clean})

    # ---- Scripts: no outputs, no dataset ----
    (CASES / "07_oversample_before_split.py").write_text('''"""Detect equipment failures."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

df = pd.read_csv("failures.csv")
healthy = df[df["failure"] == 0]
failed = df[df["failure"] == 1]
failed_up = resample(failed, replace=True, n_samples=len(healthy), random_state=0)
balanced = pd.concat([healthy, failed_up])

X = balanced.drop(columns=["failure"])
y = balanced["failure"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
clf = RandomForestClassifier(min_samples_leaf=5).fit(X_train, y_train)
print(classification_report(y_test, clf.predict(X_test)))
''')
    (CASES / "08_post_outcome_feature.py").write_text('''"""Predict, at admission time, whether a patient will die during the hospital stay."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

stays = pd.read_csv("hospital_stays.csv")
features = [
    "age",
    "heart_rate_at_admission",
    "creatinine_at_admission",
    "autopsy_ordered",
]
X_train, X_test, y_train, y_test = train_test_split(
    stays[features], stays["died_in_hospital"], stratify=stays["died_in_hospital"], random_state=0
)
model = HistGradientBoostingClassifier().fit(X_train, y_train)
risk = model.predict_proba(X_test)[:, 1]
print("ROC AUC", roc_auc_score(y_test, risk))
print("PR AUC", average_precision_score(y_test, risk))
''')
    (CASES / "09_manual_feature_selection.py").write_text('''"""Classify disease status from 5,000 gene expression levels measured on 80 patients."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

genes = pd.read_csv("expression.csv")
strength = genes.corr()["disease"].abs().drop("disease")
top_genes = strength.nlargest(20).index

X_train, X_test, y_train, y_test = train_test_split(
    genes[top_genes], genes["disease"], stratify=genes["disease"], random_state=0
)
clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print("AUC", roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]))
''')
    (CASES / "10_sound_forecast.py").write_text('''"""Forecast next-day electricity demand with a time-based split."""
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("demand.csv", parse_dates=["date"]).sort_values("date")
df["lag_1"] = df["demand"].shift(1)
df["lag_7"] = df["demand"].shift(7)
df = df.dropna()

train = df[df["date"] < "2024-01-01"]
test = df[df["date"] >= "2024-01-01"]
features = ["lag_1", "lag_7"]

search = GridSearchCV(
    make_pipeline(StandardScaler(), Ridge()),
    {"ridge__alpha": [0.1, 1, 10]},
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error",
)
search.fit(train[features], train["demand"])
print("Model MAE", mean_absolute_error(test["demand"], search.predict(test[features])))
print("Naive MAE", mean_absolute_error(test["demand"], test["lag_1"]))
''')
    (CASES / "11_tuned_on_test.py").write_text('''"""Predict house prices."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

homes = pd.read_csv("homes.csv")
X = homes.drop(columns=["price"])
y = homes["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

best_depth, best_mae = None, float("inf")
for depth in [2, 4, 8, 16, 32]:
    model = RandomForestRegressor(max_depth=depth, random_state=0)
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    if mae < best_mae:
        best_depth, best_mae = depth, mae
print("Best depth", best_depth, "MAE", best_mae)
''')
    (CASES / "12_wrong_metric_no_split.py").write_text('''"""Classify support emails as urgent or not."""
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.naive_bayes import GaussianNB

emails = pd.read_csv("email_features.csv")
X = emails.drop(columns=["urgent"])
y = emails["urgent"]
model = GaussianNB()
model.fit(X, y)
pred = model.predict(X)
print("MSE", mean_squared_error(y, pred))
''')


if __name__ == "__main__":
    main()
