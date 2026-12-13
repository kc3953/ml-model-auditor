"""Predict, at admission time, whether a patient will die during the hospital stay."""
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
