import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data
df = pd.read_csv("energydata_complete.csv", parse_dates=["date"])

# 2. First look
print(df.shape)
print(df.head())

# 3. Average energy use per hour of the day
df["hour"] = df["date"].dt.hour
hourly = df.groupby("hour")["Appliances"].mean()
print(hourly)

# 4. Plot it
hourly.plot(kind="bar")
plt.title("Average appliance energy use by hour")
plt.xlabel("Hour of day")
plt.ylabel("Energy (Wh)")
plt.savefig("energy_by_hour.png", dpi=150, bbox_inches="tight")
plt.show()
# 5. Weekday vs weekend
df["is_weekend"] = df["date"].dt.dayofweek >= 5
pattern = df.groupby(["hour", "is_weekend"])["Appliances"].mean().unstack()
pattern.columns = ["Weekday", "Weekend"]
print(pattern)

pattern.plot()
plt.title("Energy use by hour: weekday vs weekend")
plt.xlabel("Hour of day")
plt.ylabel("Energy (Wh)")
plt.savefig("weekday_vs_weekend.png", dpi=150, bbox_inches="tight")
plt.show()
# 6. What is related to energy use?
corr = df.corr(numeric_only=True)["Appliances"].drop("Appliances").sort_values()
print(corr)

corr.plot(kind="barh", figsize=(8, 10))
plt.title("Correlation of each sensor with appliance energy use")
plt.xlabel("Correlation")
plt.savefig("correlation.png", dpi=150, bbox_inches="tight")
plt.show()
