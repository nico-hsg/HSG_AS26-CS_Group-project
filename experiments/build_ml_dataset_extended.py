
# =============================================================================
# SNOW-PROOF - HISTORICAL DATASET CREATION
# AI USAGE DECLARATION (Julian)
# =============================================================================
# Tool and model: ChatGPT (OpenAI), model GPT-6.
# Full AI usage details: see ../GENAI_LOG.md.
#
# This script preserves the original historical-data experiments
# performed interactively in the VS Code Python console on
# 18 November 2026.
#
# ChatGPT generated the Python code through multiple conversations
# and follow-up requests. Julian executed the suggested commands
# locally, shared results and errors with ChatGPT, asked questions
# and discussed the subsequent experiments and findings.
#
# The original work included exploratory data-quality checks and
# Tests 23-26, which extended the historical ML dataset back to 2000.
# These experiments were originally executed step by step rather
# than as one complete Python script.
#
# The code was subsequently preserved in this standalone archive
# for documentation and reproducibility. The resulting dataset
# was verified against the original labelled observations.
#
# The raw snow measurements originate from MeteoSwiss, not from AI.
# ChatGPT assisted with the code used to process, validate and
# combine these measurements into a model-ready dataset.
#
# Test 26 creates ml_dataset_extended.csv.
# For the experimental methodology and results, see README.md.
#
# Required inputs:
# - snowproof.db
# - ml_dataset.csv
#
# WARNING:
# Running this script writes ml_dataset_extended.csv
# to the current working directory.
# Do not execute without checking the output path.
# =============================================================================


import sqlite3
import pandas as pd

conn = sqlite3.connect("snowproof.db")

data = pd.read_sql_query(
    "SELECT station_code, date, snow_depth_cm FROM snow_depth_table",
    conn
)

conn.close()

# Convert dates and select winter months
data["date"] = pd.to_datetime(data["date"])
winter = data[data["date"].dt.month.isin([12, 1, 2, 3, 4])].copy()

# Group measurements into historical periods
winter["period"] = pd.cut(
    winter["date"].dt.year,
    bins=[1800, 1989, 1999, 2009, 2014, 2023, 2100],
    labels=[
        "Before 1990",
        "1990-1999",
        "2000-2009",
        "2010-2014",
        "2015-2023",
        "2024 onward"
    ]
)

result = winter.groupby("period", observed=True).agg(
    total_rows=("date", "size"),
    valid_snow_days=("snow_depth_cm", "count"),
    stations=("station_code", "nunique")
)

print(result.to_string())



# Examine historical data quality for each station

older = winter[
    winter["date"].dt.year.between(2000, 2014)
].copy()

station_quality = older.groupby("station_code").agg(
    total_days=("date", "size"),
    valid_days=("snow_depth_cm", "count")
)

station_quality["valid_percent"] = (
    station_quality["valid_days"]
    / station_quality["total_days"] * 100
).round(1)

station_quality = station_quality.sort_values(
    "valid_days", ascending=False
)

print(station_quality.to_string())



# Test 23: Count valid seven-day ski weeks before 2015

snow = winter.sort_values(
    ["station_code", "date"]
).copy()

groups = snow.groupby("station_code")

# Find the start date of every possible seven-day window
snow["week_start"] = groups["date"].shift(6)

# Count valid snow measurements within each seven-day window
snow["valid_days"] = groups["snow_depth_cm"].transform(
    lambda values: values.notna().rolling(7).sum()
)

# A valid week requires seven consecutive calendar days
snow["consecutive"] = (
    (snow["date"] - snow["week_start"])
    == pd.Timedelta(days=6)
)

# Keep only complete weeks with seven valid measurements
valid_weeks = snow[
    snow["consecutive"] &
    (snow["valid_days"] == 7)
].copy()

# Count available weeks by station and time period
valid_weeks["period"] = pd.cut(
    valid_weeks["week_start"].dt.year,
    bins=[1999, 2014, 2023],
    labels=["2000-2014", "2015-2023"]
)

counts = valid_weeks.groupby(
    ["station_code", "period"],
    observed=True
).size().unstack(fill_value=0)

counts = counts.reindex(
    columns=["2000-2014", "2015-2023"],
    fill_value=0
)

print(counts.to_string())
print("\nTOTAL:")
print(counts.sum().to_string())



# Test 24: Check weeks crossing the end of 2023

current_weeks = valid_weeks[
    valid_weeks["week_start"].dt.year.between(2015, 2023)
].copy()

current_weeks["week_end"] = current_weeks["week_start"] + pd.Timedelta(days=6)

# Keep only weeks ending before 2024
same_period = current_weeks[
    current_weeks["week_end"] < pd.Timestamp("2024-01-01")
]

print("All counted weeks:", len(current_weeks))
print("Weeks ending before 2024:", len(same_period))
print("Previous ML dataset:", 23046)
print("Difference:", len(same_period) - 23046)



# Test 25: Prepare and verify extended ML labels

# Load the existing validated ML dataset
old_ml = pd.read_csv(
    "ml_dataset.csv",
    parse_dates=["week_start"]
)

# Calculate average snow depth over seven consecutive days
snow["average_depth"] = snow.groupby(
    "station_code"
)["snow_depth_cm"].transform(
    lambda values: values.rolling(7).mean()
)

# Keep complete seven-day windows
extended = snow[
    snow["consecutive"] &
    (snow["valid_days"] == 7)
].copy()

# Only use stations from our existing ML dataset
extended = extended[
    extended["station_code"].isin(
        old_ml["station_code"].unique()
    )
].copy()

# Use weeks between 2000 and the end of 2023
extended = extended[
    (extended["week_start"] >= pd.Timestamp("2000-01-01")) &
    (extended["date"] < pd.Timestamp("2024-01-01"))
].copy()

# Apply the same definition of a good ski week
extended["good_week"] = (
    extended["average_depth"] >= 50
).astype(int)

# Keep the relevant columns
extended = extended[
    ["station_code", "week_start", "good_week"]
].copy()

# Compare existing labels with the newly calculated ones
comparison = old_ml[
    ["station_code", "week_start", "good_week"]
].merge(
    extended,
    on=["station_code", "week_start"],
    how="outer",
    suffixes=("_old", "_new"),
    indicator=True,
    validate="one_to_one"
)

missing = (comparison["_merge"] == "left_only").sum()

different = (
    (comparison["_merge"] == "both") &
    (comparison["good_week_old"] != comparison["good_week_new"])
).sum()

print("Extended examples:", len(extended))
print("Existing examples:", len(old_ml))
print("Existing examples missing:", missing)
print("Different labels:", different)

assert len(extended) == 48926
assert missing == 0
assert different == 0

print("Test 25 passed!")



# Test 26: Save the extended ML dataset separately

# Add station altitudes from our original dataset
altitudes = old_ml[
    ["station_code", "altitude_m"]
].drop_duplicates(subset=["station_code"])

extended_ml = extended.merge(
    altitudes,
    on="station_code",
    how="left",
    validate="many_to_one"
)

# Create the features used by our Random Forest
extended_ml["year"] = extended_ml["week_start"].dt.year
extended_ml["month"] = extended_ml["week_start"].dt.month
extended_ml["day"] = extended_ml["week_start"].dt.day

# Match our original dataset's column order
extended_ml = extended_ml[
    [
        "station_code",
        "week_start",
        "year",
        "good_week",
        "altitude_m",
        "month",
        "day"
    ]
].sort_values(
    ["station_code", "week_start"]
).reset_index(drop=True)

# Check the extended data before saving
assert len(extended_ml) == 48926
assert extended_ml["altitude_m"].notna().all()
assert extended_ml["good_week"].isin([0, 1]).all()
assert not extended_ml.duplicated(
    ["station_code", "week_start"]
).any()

# Save under a NEW filename
extended_ml.to_csv(
    "ml_dataset_extended.csv",
    index=False
)

print("Extended dataset saved!")
print("Examples:", len(extended_ml))
print("Stations:", extended_ml["station_code"].nunique())
print("Earliest week:", extended_ml["week_start"].min())
print("Latest week:", extended_ml["week_start"].max())
print("Test 26 passed!")
