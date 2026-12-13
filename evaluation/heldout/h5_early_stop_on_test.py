"""Predict insurance claim cost."""
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

claims = pd.read_parquet("claims.parquet")
y = claims["cost"]
X = claims.drop("cost", axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=8)
reg = lgb.LGBMRegressor(n_estimators=5000)
reg.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[lgb.early_stopping(100)])
print("MAE", mean_absolute_error(y_test, reg.predict(X_test)))
