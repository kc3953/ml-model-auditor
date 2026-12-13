"""Classify support emails as urgent or not."""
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
