"""
ANT Fleet Risk - Q5 Step 1: Load and explore the Hive export
Input : events_features.tsv  (geolocation joined to trucks + drivers in Hive)
Output: printed summaries, q5_velocity_by_class.png, q5_model_data.csv
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Hive export (tab separated, header included)
df = pd.read_csv("events_features.tsv", sep="\t")

# Target: 1 = abnormal telematics event, 0 = normal driving
df["abnormal"] = (df["event"] != "normal").astype(int)

# Engineered features. Data ends June 2013, so ages are measured from then.
ref = pd.Timestamp("2013-06-30")
df["truck_age"] = 2013 - df["manufacture_year"]
df["driver_tenure_yrs"] = (ref - pd.to_datetime(df["certified_date"])).dt.days / 365.25

print("Rows:", len(df))
print(f"Abnormal: {df['abnormal'].sum()} ({df['abnormal'].mean():.2%})")
print("\nFeature ranges:")
print(df[["velocity", "truck_age", "driver_tenure_yrs"]].describe().round(1))

# Does speed separate abnormal from normal?
print("\nVelocity by class:")
print(df.groupby("abnormal")["velocity"].describe().round(1))

# Abnormal RATE by group (not raw counts, so busy groups don't dominate)
for col in ["state", "model", "truck_age", "wage_plan", "idling_ind"]:
    r = df.groupby(col)["abnormal"].agg(["sum", "count", "mean"])
    r.columns = ["abnormal", "readings", "rate"]
    print(f"\nAbnormal rate by {col}:")
    print(r.sort_values("rate", ascending=False).round(4))

# Correlation of numeric features with the target
num = ["velocity", "idling_ind", "truck_age", "driver_tenure_yrs"]
print("\nCorrelation with abnormal:")
print(df[num + ["abnormal"]].corr()["abnormal"].drop("abnormal").round(3))

# Chart for slide 7: velocity distribution, normal vs abnormal
plt.figure(figsize=(8, 4.5))
sns.boxplot(data=df, x="abnormal", y="velocity")
plt.xticks([0, 1], ["Normal", "Abnormal"])
plt.xlabel("")
plt.ylabel("Velocity (mph)")
plt.title("Velocity: normal vs abnormal events")
plt.tight_layout()
plt.savefig("q5_velocity_by_class.png", dpi=150)

# Save the prepared table for the modelling steps
df.to_csv("q5_model_data.csv", index=False)
print("\nSaved q5_velocity_by_class.png and q5_model_data.csv")