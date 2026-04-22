import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


# 1. LOAD DATA
data = pd.read_csv("./bike-sharing-dataset.csv")

# 2. FEATURE ENGINEERING (TIME)
data["date_time"] = pd.to_datetime(data["date_time"])

data["hour"] = data["date_time"].dt.hour
data["weekday"] = data["date_time"].dt.weekday
data["month"] = data["date_time"].dt.month

# cyclical encoding
data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

# 3. TIME SERIES (LAG FEATURE)
def create_ts_data(data, target_col="users", window_size=3):
    df = data.copy()
    
    for i in range(1, window_size + 1):
        df[f"{target_col}_lag_{i}"] = df[target_col].shift(i)
    
    df = df.dropna()
    return df

data = create_ts_data(data, target_col="users", window_size=3)

# 4. DROP COLUMNS
data = data.drop(columns=["date_time", "hour", "month"])

# 5. SPLIT X, y
X = data.drop("users", axis=1)
y = data["users"]

# Time Series split (KHÔNG random)
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 6. DEFINE FEATURES
lag_cols = ["users_lag_1", "users_lag_2", "users_lag_3"]

numerical_cols = ["temp", "atemp", "hum", "windspeed"] + lag_cols
cat_cols = ["weather"]
bin_cols = ["holiday", "workingday"]

# 7. PREPROCESS PIPELINE
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("bin", "passthrough", bin_cols),
        ("cyc", "passthrough", ["hour_sin", "hour_cos", "month_sin", "month_cos", "weekday"])
    ]
)

# 8. MODEL
model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        random_state=42
    ))
])

# model = Pipeline(steps=[
#     ("preprocess", preprocessor),
#     ("regressor", XGBRegressor(
#         n_estimators=300,
#         learning_rate=0.05,
#         max_depth=6,
#         random_state=42
#     ))
# ])

# 9. TRAIN
model.fit(X_train, y_train)

# 10. EVALUATE

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))