
# Snow-Proof: Updated ML dataset creation
#
# Original Python code from the PowerShell command used
# on 19 November 2026.
#
# Originally executed using a PowerShell here-string
# piped directly into Python.
#
# Creates ml_dataset_updated.csv by combining:
# - ml_dataset.csv
# - ml_test_2024_2025.csv
# - newly generated winter labels for 2025-2026
#
# Required inputs:
# - ml_dataset.csv
# - ml_test_2024_2025.csv
# - data.py
# - streamlit_app.py
# - MeteoSwiss snow-depth data
#
# WARNING:
# Running this script writes ml_dataset_updated.csv
# to the current working directory.
# Do not execute without checking the output path.


import pandas as pd
from data import load_snow_depth
from streamlit_app import label_good_weeks

# 1. Existing validated datasets
old = pd.read_csv("ml_dataset.csv", parse_dates=["week_start"])
recent = pd.read_csv("ml_test_2024_2025.csv", parse_dates=["week_start"])

# 2. Prepare new winter data using existing functions
station_altitudes = old.drop_duplicates("station_code").set_index("station_code")["altitude_m"]
new_parts = []

for code in sorted(station_altitudes.index):
    snow = load_snow_depth(code, "2025-12-01", "2026-04-30")
    labels = label_good_weeks(snow)
    labels = labels.dropna(subset=["good_week"]).copy()

    if labels.empty:
        continue

    labels["altitude_m"] = station_altitudes[code]
    labels["month"] = labels["week_start"].dt.month
    labels["day"] = labels["week_start"].dt.day
    new_parts.append(labels)

new = pd.concat(new_parts, ignore_index=True)

# 3. Check whether overlapping labels agree
keys = ["station_code", "week_start"]
overlap = recent.merge(new, on=keys, suffixes=("_old", "_new"))

conflicts = (
    overlap["good_week_old"] != overlap["good_week_new"]
).sum()

print("\nOverlapping labels:", len(overlap))
print("Conflicting labels:", conflicts)

if conflicts > 0:
    raise ValueError("Conflicting labels found. Dataset not saved.")

# 4. Combine without duplicate station-week pairs
columns = ["station_code", "week_start", "year",
           "good_week", "altitude_m", "month", "day"]

combined = pd.concat(
    [old[columns], recent[columns], new[columns]],
    ignore_index=True
)

# Check all duplicates BEFORE removing any
duplicates = combined.duplicated(keys).sum()
print("Duplicate rows before cleanup:", duplicates)

combined = combined.drop_duplicates(
    subset=keys, keep="first"
).sort_values(keys).reset_index(drop=True)

# 5. Verify the updated dataset
assert combined.duplicated(keys).sum() == 0
assert combined[columns].isna().sum().sum() == 0

# Make sure the data does not contain weeks after April 2026
assert (
    combined["week_start"] + pd.Timedelta(days=6)
    <= pd.Timestamp("2026-04-30")
).all()

combined.to_csv("ml_dataset_updated.csv", index=False)

print("\nUPDATED DATASET CREATED")
print("Total examples:", len(combined))
print("Stations:", combined["station_code"].nunique())
print("First date:", combined["week_start"].min())
print("Last date:", combined["week_start"].max())
print("Duplicate station-weeks:", combined.duplicated(keys).sum())
print("Missing values:", combined.isna().sum().sum())
print("\nRows by starting year:")
print(combined.groupby(combined["week_start"].dt.year).size())
