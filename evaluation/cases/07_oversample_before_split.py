"""Detect equipment failures."""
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
