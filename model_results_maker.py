"""
Runs the walk-forward test once and saves the results, so the website only has to read a small CSV.
Run it by hand from the project folder whenever the model changes:   python model_results_maker.py
"""

# =============================================================================
# AI USAGE DECLARATION - model_results_maker.py (Fabio)
# =============================================================================
# Tool and model: Claude Code (Anthropic), model Claude Opus 5.5.
# Full details (date, what we asked, what we used, what we changed): see GENAI_LOG.md.
#
# How AI was used:
# The whole script: written by the assistant at Fabio's request; Fabio reviewed and tested it.
# =============================================================================

import pandas as pd
from streamlit_app import test_model

# Julian's original dataset from the experiments: one row per week and station, with the good_week label
# and the altitude. The test only uses the years up to 2023, and this file has the same weeks as
# ml_dataset_updated.csv in the order Julian used, so the page shows the same numbers as experiments/README.md.
dataset = pd.read_csv("experiments/ml_dataset.csv")

# Only these three columns go in as labels. The dataset already has altitude_m, and test_model() adds it
# again from the stations table, so passing it twice would create altitude_m_x / altitude_m_y and crash.
labels = dataset[["station_code", "week_start", "good_week"]]

# The station altitudes come from the same file, so no internet download is needed.
stations = dataset[["station_code", "altitude_m"]].drop_duplicates()

# Run the test and save the results table for the "About our model" page.
results = test_model(labels, stations)
results.to_csv("model_results.csv", index=False)
print(results)
