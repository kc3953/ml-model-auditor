"""Estimate delivery time in minutes from order details known when the order is placed."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def load(path):
    frame = pd.read_csv(path)
    return frame.drop(columns=["delivery_minutes"]), frame["delivery_minutes"]


def main():
    X, y = load("orders.csv")
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.2, random_state=1)

    model = XGBRegressor(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=50)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    baseline = np.full(len(y_test), y_train.median())
    print("Baseline MAE", mean_absolute_error(y_test, baseline))
    print("Train MAE", mean_absolute_error(y_train, model.predict(X_train)))
    print("Test MAE", mean_absolute_error(y_test, model.predict(X_test)))


if __name__ == "__main__":
    main()
