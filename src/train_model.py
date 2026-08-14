import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# 1. Load Dataset
# -----------------------------

data_path = "data/retail_sales.csv"

df = pd.read_csv(data_path)

print("Dataset loaded successfully!")
print(df.head())


# -----------------------------
# 2. Convert Date
# -----------------------------

df["Date"] = pd.to_datetime(df["Date"])


# -----------------------------
# 3. Create Date Features
# -----------------------------

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek


# -----------------------------
# 4. Select Features
# -----------------------------

features = [
    "Store",
    "Product",
    "Price",
    "Promotion",
    "Holiday",
    "Year",
    "Month",
    "Day",
    "DayOfWeek"
]

target = "Sales"

X = df[features]
y = df[target]


# -----------------------------
# 5. Train-Test Split
# -----------------------------

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# -----------------------------
# 6. Create ML Model
# -----------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# -----------------------------
# 7. Train Model
# -----------------------------

model.fit(X_train, y_train)

print("Model training completed!")


# -----------------------------
# 8. Make Predictions
# -----------------------------

predictions = model.predict(X_test)


# -----------------------------
# 9. Evaluate Model
# -----------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)


print("\nModel Performance")
print("------------------------")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)


# -----------------------------
# 10. Save Model
# -----------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/demand_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/demand_model.pkl")
