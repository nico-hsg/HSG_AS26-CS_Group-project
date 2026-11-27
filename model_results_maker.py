"""
Runs the walk-forward test once and saves the results, so the website only has to read a small CSV.
Run it by hand from the project folder whenever the model changes:   python model_results_maker.py
"""
import pandas as pd
from streamlit_app import test_model

# Our prepared dataset: one row per week and station, with the good_week label and the altitude.
dataset = pd.read_csv("ml_dataset_updated.csv")

# Only these three columns go in as labels. The dataset already has altitude_m, and test_model() adds it
# again from the stations table, so passing it twice would create altitude_m_x / altitude_m_y and crash.
labels = dataset[["station_code", "week_start", "good_week"]]

# The station altitudes come from the same file, so no internet download is needed.
stations = dataset[["station_code", "altitude_m"]].drop_duplicates()

# Run the test and save the results table for the "About our model" page.
results = test_model(labels, stations)
results.to_csv("model_results.csv", index=False)
print(results)
