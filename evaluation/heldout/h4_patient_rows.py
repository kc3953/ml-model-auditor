"""Detect pneumonia from X-ray features. Each patient has between 3 and 12 images, one row per image."""
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

images = pd.read_csv("xray_features.csv")
labels = images.pop("pneumonia")
patient = images.pop("patient_id")

train_x, test_x, train_y, test_y = train_test_split(images, labels, stratify=labels, test_size=0.2, random_state=0)
forest = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, random_state=0)
forest.fit(train_x, train_y)
p = forest.predict_proba(test_x)[:, 1]
print("AUC", roc_auc_score(test_y, p), "AP", average_precision_score(test_y, p))
