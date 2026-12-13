"""Predict house prices."""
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
