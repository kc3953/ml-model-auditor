"""Predict whether a listing sells within 30 days."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

listings = pd.read_csv("listings.csv")
zip_rate = listings.groupby("zip_code")["sold_fast"].mean()
listings["zip_sold_rate"] = listings["zip_code"].map(zip_rate)

X = listings[["price", "bedrooms", "zip_sold_rate"]]
y = listings["sold_fast"]
results = []
for train_idx, valid_idx in StratifiedKFold(n_splits=5, shuffle=True, random_state=2).split(X, y):
    rf = RandomForestClassifier(min_samples_leaf=10, random_state=2)
    rf.fit(X.iloc[train_idx], y.iloc[train_idx])
    results.append(f1_score(y.iloc[valid_idx], rf.predict(X.iloc[valid_idx])))
print("F1", sum(results) / len(results))
