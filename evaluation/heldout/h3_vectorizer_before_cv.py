"""Detect spam messages."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def featurize(messages):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    return vec.fit_transform(messages)


data = pd.read_csv("sms.csv")
features = featurize(data["message"])
folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
scores = cross_val_score(LogisticRegression(max_iter=500), features, data["is_spam"], cv=folds, scoring="f1")
print("F1", scores.mean())
