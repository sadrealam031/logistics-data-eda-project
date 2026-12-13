import os
import pandas as pd

# ==========================================
# WEEK 2 - STEP 2: PANDAS SUMMARY & PATTERNS
# ==========================================

enriched_path = os.path.join("eda_output", "eda_yellow_tripdata_2025_01.parquet")

if not os.path.exists(enriched_path):
    raise FileNotFoundError(
        f"Enriched file nahi mili: {enriched_path}. "
        "Pehle eda_step1.py run karein."
    )

df = pd.read_parquet(enriched_path)
print("Enriched dataset loaded! Shape:", df.shape)

# 1. Core Logistics Metrics Summary (on sensible operational bounds)
valid_ops = df[
    (df["trip_duration_min"] > 0)
    & (df["trip_duration_min"] <= 180)
    & (df["avg_speed_mph"] > 0)
    & (df["avg_speed_mph"] <= 100)
]

print("\n--- 1. Operational Metrics Summary (Duration <= 180m, Speed <= 100mph) ---")
print(valid_ops[[
    "trip_distance",
    "trip_duration_min",
    "avg_speed_mph",
    "fare_amount",
    "tip_amount",
    "total_amount"
]].describe().round(2))

# 2. Hourly Demand & Average Speed
hourly_summary = df.groupby("pickup_hour").agg(
    total_trips=("VendorID", "count"),
    avg_distance=("trip_distance", "mean"),
    avg_duration_min=("trip_duration_min", "mean"),
    avg_fare=("fare_amount", "mean")
).round(2)

print("\n--- 2. Top 5 Busiest Pickup Hours ---")
print(hourly_summary.sort_values("total_trips", ascending=False).head(5))

print("\n--- 3. Quietest 5 Pickup Hours ---")
print(hourly_summary.sort_values("total_trips", ascending=True).head(5))

# 4. Day of Week Breakdown
day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]
daily_summary = (
    df.groupby("pickup_day")
    .agg(
        total_trips=("VendorID", "count"),
        median_distance=("trip_distance", "median"),
        median_fare=("fare_amount", "median"),
        mean_total=("total_amount", "mean")
    )
    .reindex(day_order)
    .round(2)
)

print("\n--- 4. Daily Trip & Fare Summary ---")
print(daily_summary)

# 5. Weekday vs. Weekend
weekend_summary = df.groupby("is_weekend").agg(
    total_trips=("VendorID", "count"),
    share_pct=("VendorID", lambda s: len(s) / len(df) * 100),
    mean_distance=("trip_distance", "mean"),
    mean_fare=("fare_amount", "mean")
).round(2)

print("\n--- 5. Weekday (False) vs. Weekend (True) ---")
print(weekend_summary)

# 6. Flagged Records Check (from Week 1)
print("\n--- 6. Flagged Records Count ---")
print("Negative fare flagged:", int(df["negative_fare_flag"].sum()))
print("Unusual passenger (>6) flagged:", int(df["unusual_passenger_flag"].sum()))

# Save summary tables for report reference
os.makedirs("eda_output/tables", exist_ok=True)
hourly_summary.to_csv("eda_output/tables/hourly_summary.csv")
daily_summary.to_csv("eda_output/tables/daily_summary.csv")
print("\nSummary CSV tables saved in eda_output/tables/")