import pandas as pd
import joblib


# -----------------------------
# 1. Load Trained Model
# -----------------------------

model = joblib.load("models/demand_model.pkl")

print("Model loaded successfully!")


# -----------------------------
# 2. Create Future Date
# -----------------------------

future_date = pd.Timestamp("2026-02-01")


# -----------------------------
# 3. Create Input Data
# -----------------------------

data = pd.DataFrame({
    "Store": [1],
    "Product": [101],
    "Price": [500],
    "Promotion": [1],
    "Holiday": [0],
    "Year": [future_date.year],
    "Month": [future_date.month],
    "Day": [future_date.day],
    "DayOfWeek": [future_date.dayofweek]
})


# -----------------------------
# 4. Predict Demand
# -----------------------------

prediction = model.predict(data)


print("\nDemand Forecast")
print("----------------------")
print("Date:", future_date.date())
print("Store: 1")
print("Product: 101")
print("Predicted Sales:", round(prediction[0], 2))