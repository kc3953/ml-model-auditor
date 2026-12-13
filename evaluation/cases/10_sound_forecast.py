"""Forecast next-day electricity demand with a time-based split."""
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
