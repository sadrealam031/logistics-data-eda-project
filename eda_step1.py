import os
import numpy as np
import pandas as pd

# ==========================================
# WEEK 2 - STEP 1: LOAD & FEATURE ENGINEERING
# ==========================================

parquet_path = os.path.join(
    "cleaned_output",
    "cleaned_yellow_tripdata_2025_01.parquet"
)

if not os.path.exists(parquet_path):
    raise FileNotFoundError(
        f"Cleaned parquet file nahi mili: {parquet_path}. "
        "Pehle Step 6 ka saving code run karein."
    )

df = pd.read_parquet(parquet_path)
print("Cleaned Parquet loaded successfully!")
print("Shape:", df.shape)

# 1. Ensure datetime columns are proper datetime objects
df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])

# 2. Engineer logistics features
df["trip_duration_min"] = (
    df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
).dt.total_seconds() / 60.0

df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
df["pickup_day"] = df["tpep_pickup_datetime"].dt.day_name()
df["pickup_dayofweek"] = df["tpep_pickup_datetime"].dt.dayofweek  # 0=Mon, 6=Sun
df["is_weekend"] = df["pickup_dayofweek"] >= 5

# Average speed (mph) only where duration > 0 and distance > 0
valid_motion = (df["trip_duration_min"] > 0) & (df["trip_distance"] > 0)
df["avg_speed_mph"] = np.where(
    valid_motion,
    df["trip_distance"] / (df["trip_duration_min"] / 60.0),
    np.nan
)

# 3. Quick check on engineered features
print("\nEngineered Columns Preview:")
print(df[[
    "trip_distance",
    "trip_duration_min",
    "avg_speed_mph",
    "pickup_hour",
    "pickup_day",
    "is_weekend"
]].head())

print("\nEngineered Numerical Summary:")
print(df[[
    "trip_distance",
    "trip_duration_min",
    "avg_speed_mph",
    "fare_amount",
    "total_amount"
]].describe())

# 4. Save enriched dataset for Steps 2 & 3
os.makedirs("eda_output", exist_ok=True)
enriched_path = os.path.join("eda_output", "eda_yellow_tripdata_2025_01.parquet")
df.to_parquet(enriched_path, index=False)
print(f"\nEnriched dataset saved to: {enriched_path}")