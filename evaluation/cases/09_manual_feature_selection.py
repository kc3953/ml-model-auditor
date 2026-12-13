"""Classify disease status from 5,000 gene expression levels measured on 80 patients."""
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
