def save_model_results():
    """
    Goal:     Run the walk-forward test once and save the results, so the website only has to read a small CSV.
    Website:  Not visible. Creates model_results.csv for the "About our model" tab.
    Returns:  nothing
    Note:     Not called by the app. Run it by hand when the model changes:
              python -c "from streamlit_app import save_model_results; save_model_results()"
    """
    # Our prepared dataset: one row per week and station, with the good_week label and the altitude.
    dataset = pd.read_csv("ml_dataset_updated.csv")

    # Only these three columns go in as labels, because test_model() adds altitude_m itself.
    # Passing it twice would create altitude_m_x / altitude_m_y and crash.
    labels = dataset[["station_code", "week_start", "good_week"]]

    # The station altitudes come from the same file, so no internet download is needed.
    stations = dataset[["station_code", "altitude_m"]].drop_duplicates()

    # Run the test and save the results table for the About page.
    results = test_model(labels, stations)
    results.to_csv("model_results.csv", index=False)
