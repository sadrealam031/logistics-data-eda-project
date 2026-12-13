import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# WEEK 2 - STEP 3: VISUALIZATIONS
# ==========================================

sns.set_theme(style="whitegrid")
enriched_path = os.path.join("eda_output", "eda_yellow_tripdata_2025_01.parquet")
plots_dir = os.path.join("eda_output", "plots")
os.makedirs(plots_dir, exist_ok=True)

df = pd.read_parquet(enriched_path)
print("Loaded dataset for plotting:", df.shape)

# Operational filter for clean visual readability
plot_df = df[
    (df["trip_duration_min"] > 0)
    & (df["trip_duration_min"] <= 180)
    & (df["trip_distance"] > 0)
    & (df["trip_distance"] <= 50)
    & (df["fare_amount"] >= 0)
    & (df["fare_amount"] <= 250)
].copy()

sample_df = plot_df.sample(n=min(50000, len(plot_df)), random_state=42)

# 1. Hourly Trip Demand
hourly_counts = df.groupby("pickup_hour").size()
plt.figure(figsize=(10, 5))
sns.lineplot(x=hourly_counts.index, y=hourly_counts.values, marker="o")
plt.title("Hourly Trip Demand (Jan 2025)")
plt.xlabel("Pickup Hour (0-23)")
plt.ylabel("Total Trips")
plt.xticks(range(0, 24))
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "01_hourly_demand.png"), dpi=300)
plt.close()

# 2. Trip Distance Distribution (Histogram + KDE)
plt.figure(figsize=(10, 5))
sns.histplot(plot_df["trip_distance"], bins=45, kde=True)
plt.title("Trip Distance Distribution (0-50 Miles)")
plt.xlabel("Trip Distance (miles)")
plt.ylabel("Trip Count")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "02_distance_hist.png"), dpi=300)
plt.close()

# 3. Fare Amount by Day of Week (Box Plot)
day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]
plt.figure(figsize=(10, 5))
sns.boxplot(
    data=sample_df,
    x="pickup_day",
    y="fare_amount",
    order=day_order,
    showfliers=False,
)
plt.title("Fare Amount Distribution by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Fare Amount ($)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "03_fare_by_day_box.png"), dpi=300)
plt.close()

# 4. Trip Distance vs. Duration (Scatter Plot)
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=sample_df,
    x="trip_distance",
    y="trip_duration_min",
    alpha=0.25,
    s=14,
)
plt.title("Trip Distance vs. Trip Duration")
plt.xlabel("Trip Distance (miles)")
plt.ylabel("Duration (minutes)")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "04_distance_vs_duration.png"), dpi=300)
plt.close()

# 5. Correlation Heatmap
corr_cols = [
    "trip_distance",
    "trip_duration_min",
    "passenger_count",
    "fare_amount",
    "tip_amount",
    "tolls_amount",
    "total_amount",
]
plt.figure(figsize=(9, 7))
corr_matrix = plot_df[corr_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Matrix of Core Trip & Billing Metrics")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "05_correlation_heatmap.png"), dpi=300)
plt.close()

print("All 5 plots saved successfully in:", plots_dir)