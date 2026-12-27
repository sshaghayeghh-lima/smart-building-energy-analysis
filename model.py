import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load data and add time features
df = pd.read_csv("energydata_complete.csv", parse_dates=["date"])
df["hour"] = df["date"].dt.hour
df["dayofweek"] = df["date"].dt.day_of_week

# NEW: lag features (energy use in the recent past)
df["lag_10min"] = df["Appliances"].shift(1)
df["lag_1h_mean"] = df["Appliances"].shift(1).rolling(6).mean()
df = df.dropna()

# NEW: remove temperature columns (they change with the season)
temp_cols = [c for c in df.columns if c.startswith("T")]

# 2. Inputs (X) and target (y)
X = df.drop(columns=["date", "Appliances", "rv1", "rv2"] + temp_cols)
y = df["Appliances"]

# 3. Split by time
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Baseline
baseline = [y_train.mean()] * len(y_test)
print("Baseline error:", round(mean_absolute_error(y_test, baseline), 1), "Wh")

# 5. Train the model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Model error:   ", round(mean_absolute_error(y_test, pred), 1), "Wh")

# NEW: which inputs matter most?
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values()
print(importance.tail(5))

# 6. Actual vs predicted, whole test period
plt.figure(figsize=(12, 4))
plt.plot(y_test.values, label="Actual")
plt.plot(pred, label="Predicted")
plt.title("Actual vs predicted energy use (test period)")
plt.legend()
plt.savefig("prediction.png", dpi=150, bbox_inches="tight")
plt.show()