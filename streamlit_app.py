"""
Snow-Proof: where will the snow be good for your ski holiday?

The app shows Swiss ski resorts on a map. The user clicks a resort, sees its slopes, and checks
the chance of a "good ski week" for their holiday dates. A good ski week means at least 50 cm of
measured snow depth on average over 7 days in a row at the station next to the resort. The chance comes from our
own machine learning model, and we always compare it with the simple historical average.

Run it:   python -m streamlit run streamlit_app.py   (full instructions in README.md)

How this file is organised (top to bottom, in the order the app needs it):

  Section 0  Settings                         Fabio
  Section 1  Getting the data                 Nico
  Section 2  Good-week labels                 Nico + Julian
  Section 3  The machine learning model       Julian (+ Jan)
  Section 4  Location, travel, filters        Jan
  Section 5  What the user sees               Noah (+ Jan); the two About tabs: Fabio
  Section 6  The page: putting it together    Noah (navigation) + Fabio (integration)

Section 1 lives in data.py. Every function has a docstring with its goal, the part of the
website it serves, and what it returns.
"""

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import requests
from data import load_stations, load_snow_depth, load_weather, load_resorts, link_stations_to_resorts
import folium
from streamlit_folium import folium_static
import plotly.graph_objects as go #draws the interactive bar chart (model vs. historical average) in the "About our model" tab


# =============================================================================
# SECTION 0: SETTINGS (Fabio)
# The rules of our project in one place. Change a number here, and the whole app follows.
# =============================================================================

GOOD_SNOW_CM = 50                 # minimum average snow depth over the week
GOOD_WEEK_DAYS = 7                # a ski week has 7 days
SEASON_MONTHS = [12, 1, 2, 3, 4]  # December to April


# =============================================================================
# SECTION 1: GETTING THE DATA IN data.py (Nico, Task 3 and 5)
# Lives in data.py. The functions are imported at the top of this file.
# =============================================================================


# =============================================================================
# SECTION 2: GOOD-WEEK LABELS (Nico + Julian, Task 4)
# Website part: nothing visible directly. This is the "answer" the model learns from.
# =============================================================================
# =============================================================================
# AI USAGE DECLARATION - SECTION 2: GOOD-WEEK LABELS (Nico's part)
# =============================================================================
# Tool and model: Claude Code (Anthropic), model Claude Opus 5.5.
# Full details (date, what we asked, what we used, what we changed): see GENAI_LOG.md.
#
# How AI was used, per function:
# check_good_week(), label_good_weeks():
#   The docstrings and the use of the Section 0 settings were written by the assistant
#   on 28.11.2026; Nico reviewed them and checked that the labels stay the same.

# =============================================================================
# AI USAGE DECLARATION - SECTION 2: ORIGINAL LABEL LOGIC (Julian)
# =============================================================================
# Tool and model: ChatGPT (OpenAI), model GPT-6.
# Full details (date, what we asked, what we used, what we changed):
# see GENAI_LOG.md.
#
# How AI was used, per function:
# check_good_week():
#   ChatGPT generated the original function through an iterative process.
#   Julian ran tests with good, bad and incomplete weeks, reviewed the
#   results and discussed corrections with ChatGPT.
#
# label_good_weeks():
#   ChatGPT generated and iteratively refined the original function.
#   Julian tested it with real snow measurements, missing values and
#   gaps in dates, and verified the resulting labels.
#
# Both functions were first developed in test_labels.py and then
# integrated into streamlit_app.py.
#
# Later changes to the docstrings and Section 0 settings were made
# by Nico with Claude Code and are documented separately above.
# =============================================================================


def check_good_week(snow_depth):
    """
    Goal:     Decide for one week whether it was a good ski week.
    Input:    a list with the measured snow depth (cm) of each day of the week
    Website:  Not visible directly. Used by label_good_weeks().
    Returns:  1 = good (average at least GOOD_SNOW_CM), 0 = not good,
              None = unknown (not exactly GOOD_WEEK_DAYS days, or a day without measurement)
    """

    # Check that exactly one full week is available
    if len(snow_depth) != GOOD_WEEK_DAYS:
        return None

    # Check whether any snow measurement is missing
    if pd.isna(snow_depth).any():
        return None

    # Calculate average snow depth
    average = sum(snow_depth) / GOOD_WEEK_DAYS

    # Decide whether it was a good week
    if average >= GOOD_SNOW_CM:
        return 1
    else:
        return 0


def label_good_weeks(snow_data):
    """
    Goal:     For every possible week: was it a good ski week? 1 = yes, 0 = no, empty = unknown.
    Input:    the snow depth table from load_snow_depth() (one or more stations)
    Website:  Not visible directly. The model learns from these labels.
    Note:     A "week" is every period of GOOD_WEEK_DAYS days in a row (one per start day), fully
              inside SEASON_MONTHS. Periods with a gap in the dates are skipped. The rule itself is
              in check_good_week(): average snow depth of at least GOOD_SNOW_CM (team decision).
    Returns:  a table with station_code, week_start, year, good_week
    """

    # Sort measurements by station and date
    snow_data = snow_data.sort_values(["station_code", "date"])

    # Store all evaluated weeks
    results = []

    # Go through every station separately
    for station, station_data in snow_data.groupby("station_code"):

        station_data = station_data.reset_index(drop=True)

        # Check every possible seven-day period
        for i in range(len(station_data) - GOOD_WEEK_DAYS + 1):

            week_data = station_data.iloc[i:i+GOOD_WEEK_DAYS]

            start_date = week_data["date"].iloc[0]
            end_date = week_data["date"].iloc[-1]


            # Check that all seven dates are consecutive
            date_differences = week_data["date"].diff().dropna()

            if not (date_differences == pd.Timedelta(days=1)).all():
                continue



            # Only evaluate weeks fully within December-April
            if not all(month in SEASON_MONTHS
                       for month in week_data["date"].dt.month):
                continue

            # Calculate the label
            week = week_data["snow_depth_cm"].tolist()
            label = check_good_week(week)

            # Save the result
            results.append({
                "station_code": station,
                "week_start": start_date,
                "year": start_date.year,
                "good_week": label
            })

    return pd.DataFrame(results)


# =============================================================================
# SECTION 3: THE MACHINE LEARNING MODEL (Julian, Task 6 and 7; Jan helps)
# Website part: the chance in the snow check, and the "About our model" tab.
# =============================================================================


def historical_average(labels, station_code, month, day, prediction_year):
    """
    Calculate the historical chance of a good ski week.

    Use the same station and a +/-14-day calendar window.
    Only use observations from years before the prediction.
    """

    import numpy as np

    # 1. Select valid historical weeks from this station
    history = labels[
        (labels["station_code"] == station_code) &
        (labels["good_week"].notna())
    ].copy()

    if history.empty:
        return None

    # 2. Convert the dates into Pandas timestamps
    history["week_start"] = pd.to_datetime(
        history["week_start"]
    )

    # 3. Use only previous years
    history = history[
        history["week_start"].dt.year < prediction_year
    ].copy()

    if history.empty:
        return None

    # 4. Convert dates into calendar days
    # The year 2000 is used because it includes February 29
    target_date = pd.Timestamp(
        year=2000, month=month, day=day
    )
    target_day = target_date.dayofyear

    history_dates = pd.to_datetime(
        "2000-" +
        history["week_start"].dt.month.astype(str).str.zfill(2) +
        "-" +
        history["week_start"].dt.day.astype(str).str.zfill(2)
    )

    history["calendar_day"] = history_dates.dt.dayofyear

    # 5. Calculate the distance to the requested date
    distance = abs(history["calendar_day"] - target_day)

    # Also handle dates around New Year
    distance = np.minimum(distance, 366 - distance)

    # 6. Select weeks within +/-14 days
    nearby = history[distance <= 14]

    # 7. Use the nearby historical average
    if not nearby.empty:
        return float(nearby["good_week"].mean())

    # Fallback: average of all known weeks at this station
    return float(history["good_week"].mean())





@st.cache_resource
def train_model(labels, stations, training_end="2026-04-30"):
    """
    Train our Random Forest for historical snow reliability.

    Good week: average snow depth >= 50 cm over 7 days.
    """

    # 1. Add station altitude to the existing labels
    data = labels.merge(
        stations[["station_code", "altitude_m"]].drop_duplicates(
            subset=["station_code"]
        ),
        on="station_code",
        how="inner"
    )

    # 2. Remove incomplete examples
    data = data.dropna(
        subset=["good_week", "altitude_m", "week_start"]
    ).copy()

    
    # 3. Use the latest completed and validated winter
    data["week_start"] = pd.to_datetime(data["week_start"])
    data["week_end"] = data["week_start"] + pd.Timedelta(days=6)

    TRAINING_START = pd.Timestamp("2015-01-01")
    TRAINING_END = pd.Timestamp(training_end)

    data = data[
        (data["week_start"] >= TRAINING_START) &
        (data["week_end"] <= TRAINING_END)
    ].copy()


    if data.empty:
        raise ValueError("No valid training data available.")

    # 4. Create the same features as in our experiments
    data["month"] = data["week_start"].dt.month
    data["day"] = data["week_start"].dt.day

    features = [
        "altitude_m",
        "month",
        "day",
        "station_code"
    ]

    X = data[features]
    y = data["good_week"].astype(int)

    # 5. Encode the station identity
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "station",
                OneHotEncoder(handle_unknown="ignore"),
                ["station_code"]
            )
        ],
        remainder="passthrough"
    )

    # 6. Same Random Forest settings as our tested model
    forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=20,
        random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("model", forest)
    ])

    # 7. Train the model
    model.fit(X, y)

    # 8. Remember the supported training stations
    model.snowproof_station_codes = set(data["station_code"])

    model.snowproof_station_altitudes = dict(
        zip(data["station_code"], data["altitude_m"])
    )

    # 9. Show training information for verification
    print("SNOW-PROOF APP MODEL TRAINED")
    print("Training examples:", len(data))
    print("Training stations:", data["station_code"].nunique())

    return model





def test_model(labels, stations):
    """
    Evaluate our Random Forest using walk-forward validation.

    Compare the model with a historical +/-14-day baseline.
    Returns one result row per test year.
    """

    import numpy as np
    from sklearn.metrics import accuracy_score, brier_score_loss

    # Prepare the same historical dataset as in our experiments
    data = labels.merge(
        stations[["station_code", "altitude_m"]].drop_duplicates(
            subset=["station_code"]
        ),
        on="station_code",
        how="inner"
    )

    data = data.dropna(
        subset=["good_week", "altitude_m", "week_start"]
    ).copy()

    data["week_start"] = pd.to_datetime(data["week_start"])
    data["week_end"] = data["week_start"] + pd.Timedelta(days=6)

    data = data[
        (data["week_start"] >= pd.Timestamp("2015-01-01")) &
        (data["week_end"] < pd.Timestamp("2024-01-01"))
    ].copy()

    data["month"] = data["week_start"].dt.month
    data["day"] = data["week_start"].dt.day

    results = []

    # Test four years, always training only on the past
    for year in [2020, 2021, 2022, 2023]:

        year_start = pd.Timestamp(f"{year}-01-01")
        next_year = pd.Timestamp(f"{year + 1}-01-01")

        train = data[data["week_end"] < year_start].copy()

        test = data[
            (data["week_start"] >= year_start) &
            (data["week_end"] < next_year)
        ].copy()

        # Evaluate only stations available during training
        test = test[
            test["station_code"].isin(
                train["station_code"].unique()
            )
        ].copy()

        if train.empty or test.empty:
            continue

        # Train the actual app model on historical data
        
        model = train_model(
            train[["station_code", "week_start", "good_week"]],
            stations,
            training_end=f"{year - 1}-12-31"
        )


        # Predict probabilities for the test year
        X_test = test[
            ["altitude_m", "month", "day", "station_code"]
        ]
        y_test = test["good_week"].astype(int)

        rf_probabilities = model.predict_proba(X_test)[:, 1]

        rf_accuracy = accuracy_score(
            y_test,
            (rf_probabilities >= 0.5).astype(int)
        )

        rf_brier = brier_score_loss(
            y_test, rf_probabilities
        )

        # Historical +/-14-day baseline
        for dataset in [train, test]:
            dataset["calendar_day"] = pd.to_datetime(
                "2000-" +
                dataset["month"].astype(str).str.zfill(2) +
                "-" +
                dataset["day"].astype(str).str.zfill(2)
            ).dt.dayofyear

        station_history = train.groupby(
            "station_code"
        )["good_week"].mean()

        baseline_probabilities = pd.Series(
            index=test.index, dtype=float
        )

        for code, station_test in test.groupby("station_code"):

            station_train = train[
                train["station_code"] == code
            ]

            for day, rows in station_test.groupby("calendar_day"):

                distance = abs(
                    station_train["calendar_day"] - day
                )

                # Handle dates around New Year
                distance = np.minimum(distance, 366 - distance)

                nearby = station_train[distance <= 14]

                if len(nearby) > 0:
                    probability = nearby["good_week"].mean()
                else:
                    probability = station_history[code]

                baseline_probabilities.loc[rows.index] = probability

        baseline_brier = brier_score_loss(
            y_test, baseline_probabilities
        )

        # Store results for the About our model page
        results.append({
            "test_year": year,
            "train_examples": len(train),
            "test_examples": len(test),
            "rf_accuracy": rf_accuracy,
            "rf_brier": rf_brier,
            "baseline_brier": baseline_brier
        })

    return pd.DataFrame(results)




def predict_good_week(model, resort, start_date, end_date):
    """
    Estimate the probability of a good ski week for one resort.

    A good week has an average snow depth of at least 50 cm
    across seven consecutive days.
    """

    # Convert dates to Pandas timestamps
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    # Only accept a seven-day period
    if (end - start).days != 6:
        return None

    # Only accept weeks within the ski season
    week_dates = pd.date_range(start, end)

    if not all(day.month in SEASON_MONTHS for day in week_dates):
        return None

    # Get the resort's snow measurement station
    station_code = resort.get("station_code")

    if pd.isna(station_code):
        return None

    # Check whether the station was used for training
    if station_code not in model.snowproof_station_codes:
        return None

    # Get the station altitude used during training
    altitude = model.snowproof_station_altitudes[station_code]

    # Prepare the same four features as during training
    prediction_input = pd.DataFrame([{
        "altitude_m": altitude,
        "month": start.month,
        "day": start.day,
        "station_code": station_code
    }])

    # Calculate the probability of a good week
    probability = model.predict_proba(prediction_input)[0, 1]

    return float(probability)


def predict_resorts(model, resorts, start_date, end_date):
    """
    Predict good-week probabilities for multiple ski resorts.

    Returns a list of dictionaries for the resort ranking.
    """

    results = []

    # Go through each resort
    for _, resort in resorts.iterrows():

        # Predict the probability for this resort
        probability = predict_good_week(
            model, resort, start_date, end_date
        )

        # Store the result for the ranking
        results.append({
            "resort_id": resort["resort_id"],
            "week_start": str(pd.to_datetime(start_date).date()),
            "week_end": str(pd.to_datetime(end_date).date()),
            "probability": probability
        })

    return results




# =============================================================================
# SECTION 4: LOCATION, TRAVEL AND FILTERS (Jan, Task 8 and 9)
# Website part: the filters in the sidebar and the ranked list below the map.
# =============================================================================

# =============================================================================
# AI USAGE DECLARATION - SECTION 4: LOCATION, TRAVEL AND FILTERS (Jan)
# =============================================================================
# Tool and model: ChatGPT / Codex (OpenAI), model Astra 6.1.
# Full details (date, what we asked, what we used, what we changed): see GENAI_LOG.md.
#
# How AI was used, per function (overall: explanations, code review, debugging and simplification):
# check_starting_place():
#   The assistant helped with the first version, explained the location-search API
#   and helped with input handling and error messages.
# travel_time_minutes():
#   Developed and adapted by Jan with assistance. The assistant reviewed the code and
#   suggested corrections and simplifications.
# filter_resorts(), rank_resorts():
#   Jan worked through the filtering and ranking logic and wrote or adapted parts of the code.
#   The assistant answered questions, reviewed changes and also suggested implementations,
#   including the travel-filter loop and the ranking steps.
# Testing:
#   The assistant ran isolated tests with controlled examples and live checks of the transport API.
# =============================================================================

def check_starting_place(starting_place):
    """
    Find matching public transport stops for the entered place.
    Return (suggestions, message): a list of stops with IDs and names,
    plus an empty message on success or an error message if the search fails.
    """
    # Remove leading and trailing spaces.
    starting_place = starting_place.strip()



    url = "https://transport.opendata.ch/v1/locations"
    parameter = {
        "query": starting_place,
        "type": "station"
    }

    try:
        antwort = requests.get(url, params=parameter, timeout=15)
        antwort.raise_for_status()
        daten = antwort.json()

    except requests.exceptions.RequestException:
        return [], 2

    # Keep only results with a public transport stop ID. The station_success variable is used to indicate whether a valid starting location was found (1) or not (0).
    vorschlaege = []

    for station in daten.get("stations", []):
        if station.get("id") is not None:
            vorschlaege.append(station)

    if vorschlaege:
        station_success = 1
    else:
        station_success = 0

    return vorschlaege, station_success


# Cache line: written by Claude Code (Anthropic), model Claude Opus 5.5, at Fabio's request. See GENAI_LOG.md.
# Remember each answer for one hour, so the travel filter does not ask the transport API again
# for all resorts every time the user changes another filter.
@st.cache_data(ttl=3600)
def travel_time_minutes(starting_place, resort):
    """
    Goal:     How long the trip by public transport takes from the user's city / village.
    Input:    starting_place (e.g. "Zurich"), one resort with transport_stop
    Website:  "Travel time" in the resort card, and the travel time filter.
    Returns:  minutes, or nothing if the place is unknown
    """
    destination_stop = resort["transport_stop"]

    # A connection cannot be requested without a destination stop.
    if pd.isna(destination_stop) or destination_stop == "":
        return None

    # Request a connection from the starting place to the resort stop.
    url = "https://transport.opendata.ch/v1/connections"
    parameter  = {
        "from": starting_place,
        "to": destination_stop,
        "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "time": "12.00",
        "transportations[]": ["train", "bus"],
        "limit": 1,
    }
# Outlook (not part of this version): show matching public transport stops as the user
# starts typing a location, and let them select the intended stop from the suggestions.
# Use the selected stop's ID for travel-time requests to avoid ambiguous place names.


    # Send the request with a 15-second connection and read timeout.
    try:
        antwort = requests.get(url, params=parameter, timeout=15)
        antwort.raise_for_status()

    except requests.exceptions.RequestException:
        # The travel time is unknown if the request fails.
        return None

    # Read the JSON response as Python data.
    daten = antwort.json()
    verbindungen = daten["connections"]
    if not verbindungen:
        return None
    verbindung =  verbindungen [0]
    abfahrt = verbindung ["from"]["departureTimestamp"]
    ankunft = verbindung ["to"] ["arrivalTimestamp"]

    minuten = (ankunft - abfahrt)//60 
    return minuten
   



def filter_resorts(resorts, possible_cantons, starting_place, max_travelminutes):
    """
    Goal:     Keep only the resorts that match the user's filters. All filters are optional.
    Input:    the resorts, the chosen cantons, the city / village, the max travel time
    Website:  Which dots stay on the map, and "14 of 23 resorts match".
    Returns:  the filtered resorts table
    """
    filtered = resorts.copy()

    # Keep only resorts in the selected cantons.
    if possible_cantons is not None and len(possible_cantons) > 0:
        filtered = filtered[filtered["canton"].isin(possible_cantons)]
    
    if starting_place and max_travelminutes is not None:
        passende_resorts = []

        for index, resort in filtered.iterrows():
            minuten = travel_time_minutes(starting_place, resort) 

            if minuten is not None and minuten <= max_travelminutes: 
                passende_resorts.append(index)
        filtered = filtered.loc[passende_resorts ]

    return filtered


def rank_resorts(resorts, chances):
    """
    Goal:     Sort the resorts from best to worst chance of a good week.
    Input:    the resorts and their chances for the user's dates
    Website:  The ranked list below the map (only when holiday dates are set).
    Returns:  the resorts table sorted by chance, best first
    """
    # chances contains the predictions for one week (Monday to Sunday).
    columns = ["resort_id", "week_start", "week_end", "probability"]
    chances_table = pd.DataFrame(chances, columns=columns)

    # 1. Match resorts with their predictions using the resort ID.
    ranked = resorts.merge(chances_table, on="resort_id")

    # 2. Exclude resorts without a prediction or an assigned measurement station.
    ranked = ranked.dropna(subset=["probability"])
    if "station_code" in ranked.columns:
        ranked = ranked.dropna(subset=["station_code"])

    # 3. Sort by probability, highest first.
    ranked = ranked.sort_values("probability", ascending=False)

    # 4. Reset the row index and return the ranking.
    ranked = ranked.reset_index(drop=True)
    return ranked


# =============================================================================
# SECTION 5: WHAT THE USER SEES (Noah, Task 10 and 11; the two About tabs: Fabio)
# Website part: everything on the screen.
# =============================================================================


# =============================================================================
# AI USAGE DECLARATION - SECTION 5: WHAT THE USER SEES (Noah)
# =============================================================================
# Tool and model: ChatGPT (OpenAI), model GPT-6.
# Full details (date, what we asked, what we used, what we changed): see GENAI_LOG.md.

# How AI was used, per function:
# show_sidebar():
#   ChatGPT suggested suitable Streamlit functions for the filters and explained
#   how to use help texts. Noah implemented these parts himself. ChatGPT created
#   the station input validation and the travel date input, which Noah reviewed.
#   Noah implemented the travel date validation himself, and ChatGPT reviewed it.

# show_map():
#   ChatGPT recommended and created the Folium map and the initial map setup.
#   Noah reviewed the code and adjusted the zoom level. ChatGPT also implemented
#   the swisstopo map tiles, which Noah checked.
#
#   ChatGPT created the loop and connected the machine learning predictions
#   to the map. Noah reviewed this connection and implemented the circle
#   sizes and colours himself. ChatGPT hereby helped with the connection
#   between the ski resort selection and the color changing to blue.
#   Noah reviewed and checked the suggested code.
#
#   ChatGPT recommended the Folium CircleMarker function and created an
#   initial version. Noah connected the circle sizes and colours to his
#   code, while ChatGPT implemented the black circle borders.

#   ChatGPT also created the map legend explaining the snow probability
#   colours, the selected resort colour and the circle sizes.
#   Noah reviewed the legend and fixed an error.

# show_resort_snow_check():
#   ChatGPT created the entire first version of this function.
#   Noah reviewed the code, corrected several errors, adjusted the content,
#   and removed unwanted elements.

# show_holidayplanner():
#   ChatGPT supervised the restructuring of the Holidayplanner code from an
#   inline code block into a separate function. ChatGPT checked that the
#   restructuring was successful, that no code was lost, and that the
#   indentation was correct.
#
#   ChatGPT also implemented some parts of this code (primarily related to show_resort_snow_check()).
#   Noah wrote the remaining code himself, using feedback and suggestions
#   from ChatGPT.
# =============================================================================


def show_sidebar():
    """
    Goal:     The optional filters on the left side.
    Website:  Sidebar: city / village, canton, max travel time, holiday dates
    Returns:  what the user chose (e.g. a dictionary)
    """
    st.sidebar.subheader("Filters for your trip")

    # Ask whether the user wants to consider public transport travel time
    use_travel_filter = st.sidebar.checkbox(
        "Consider public transport travel time",
        value=False,
        help="Activate this option if you want to plan your ski holiday based on the travel time from your nearest train station. If you leave it unchecked, no starting station is needed and all resorts can be considered."
    )

    # Default values: no travel-time filter
    starting_place = None
    max_travelminutes = None

    # Only ask for a starting station and travel time if the user wants the public transport travel time filter
    if use_travel_filter:

        starting_place = st.sidebar.text_input(
            "Your nearest train station",
            placeholder="e.g. Zürich HB",
            help="Enter your nearest train station. We use it to calculate the public transport travel time to each ski resort."
        )

        if starting_place.strip():

            vorschlaege, station_success = check_starting_place(starting_place)

            if station_success == 1:
                st.sidebar.success("We have found a valid starting location.")

                max_travelminutes = st.sidebar.slider(
                    "Maximum travel time (minutes)",
                    min_value=30,
                    max_value=300,
                    value=120,
                    step=15,
                    help="Only ski resorts that can be reached within this travel time will be shown."
                )

            elif station_success == 0:
                st.sidebar.warning("We could not find this train station. Please check the spelling.")

            elif station_success == 2:
                st.sidebar.error("The station search is currently unavailable. Please try again later.")

    
    # Canton options read from resorts.csv (replaces the hand-typed list): written by Claude Code (Anthropic), model Claude Opus 5.5, at Fabio's request. See GENAI_LOG.md.
    possible_cantons = st.sidebar.multiselect(
        "Preferred cantons for your holiday (optional)",
        sorted(load_resorts()["canton"].unique()),
        help="Select the Swiss cantons in which you would like to go skiing. Only ski resorts in the selected cantons will be shown. If you leave this field empty, all cantons will be considered.")

    
    
    # The user selects the start and end date of the holiday in one date range field: written by ChatGPT (OpenAI), model GPT-6, at Noah's request; checked by Noah. See GENAI_LOG.md.
    st.session_state.setdefault("holiday_range", ())

    holiday_dates = st.sidebar.date_input(
    label="Holiday dates",
    key="holiday_range",
    format="DD.MM.YYYY")

    # Only assign the dates once the user has selected both dates: written by ChatGPT (OpenAI), model GPT-6, at Noah's request; checked by Noah. See GENAI_LOG.md.
    if isinstance(holiday_dates, (tuple, list)) and len(holiday_dates) == 2:
        travel_date_start = holiday_dates[0]
        travel_date_end = holiday_dates[1]
    else:
        travel_date_start = None
        travel_date_end = None
    

    # Here we check whether the date input is valid. The check consists of two parts. If any of these checks fail, we display a warning message to the user and ask them to select a valid date range
    if travel_date_start is not None and travel_date_end is not None: # The check should only take place, if the user has already entered travel dates
    
        date_error = False # This variable is used to keep track of whether any of the checks have failed. If all checks pass, we display a success message to the user

        # First check: Are both dates within the ski season?
        if travel_date_start.month not in SEASON_MONTHS or travel_date_end.month not in SEASON_MONTHS:
            st.sidebar.warning("Please select a date within the skiseason (December to April)")
            date_error = True

        # Second check: Is the selected date range exactly 7 days long?
        if (travel_date_end - travel_date_start).days != 6:
            st.sidebar.warning("Please select a date range that is exactly 7 days long")
            date_error = True

        # Only show the success message if no problems were found.
        if date_error == False:
            st.sidebar.success("You have selected a valid date range for your holiday")


    return starting_place, possible_cantons, max_travelminutes, travel_date_start, travel_date_end




def show_map(resorts, chances, selected_resort_name=None):
    """
    Goal:     The map of Switzerland with one dot per resort.
    Input:    the (filtered) resorts, and their chances if holiday dates are set
    Website:  The big map at the top, full width.
    Returns:  the resort the user clicked, or nothing
    """
    # TODO [NOAH | Task 11]
    # Hint:      folium with the swisstopo map, and streamlit_folium to show it and read the click.
    #            Bigger dot = more piste km, grey = no station, traffic light colors with dates.
    # Done when: clicking a dot opens that resort's card below the map.
    

    # Map creation and swisstopo tiles: initially created by ChatGPT (OpenAI), model GPT-6, at Noah's request; checked by Noah. See GENAI_LOG.md.
    map = folium.Map(
        location=[46.8, 8.2],       # This is the longitude and latitude of the center of Switzerland, so that the map is centered when opened
        zoom_start=8,               # This zoom level ensures the appropiate zoom of the map when loaded
        tiles=None)

    folium.TileLayer(               # Here we make sure that the map is based on swisstopos map
        tiles="https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg",
        attr="© swisstopo",
        name="swisstopo",
        overlay=False,
        control=False
    ).add_to(map) 


    # Resort loop and machine learning prediction connection: created by ChatGPT (OpenAI), model GPT-6; reviewed by Noah. Circle sizes and colours were implemented by Noah. See GENAI_LOG.md.
    for index, resort in resorts.iterrows():
    
        # Calculation of the radius of the circle, so that users can directly see the size of the resorts on the map
        map_radius = resort["piste_km_total"] / 10
    
        # This code ensures that the radius of the circle is not to big or to small, to ensure the overview of the map
        if map_radius > 20:
            map_radius = 20
        elif map_radius < 10:
            map_radius = 10 

        # Find the prediction directly in the ML output
        prediction = None

        if chances is not None:
            prediction = next(
                (
                    item for item in chances
                    if item["resort_id"] == resort["resort_id"]
                ),
                None
            )

        # To ensure greater overview, the colour of the circle should be based on the probability of a good week. 
        # Green for a high probability, orange for a medium probability, red for a low probability, grey for no given probability and blue if the resort is selected.
        if resort["name"] == selected_resort_name:
            color_circle = "blue"

        elif prediction is None or pd.isna(prediction["probability"]):
            color_circle = "grey"

        elif prediction["probability"] >= 0.7:
            color_circle = "green"

        elif prediction["probability"] >= 0.3:
            color_circle = "orange"

        else:
            color_circle = "red"


    # CircleMarker: recommended and initially created by ChatGPT (OpenAI), model GPT-6. Noah connected the circle sizes and colours; ChatGPT implemented the black borders. See GENAI_LOG.md.
    # This CircleMaker creates the circles for each skiresorts at it's actual position on the map
        folium.CircleMarker(
        location=[resort["lat"], resort["lon"]], # Based on the latitude and longitude of the resorts (given by the data code), the circles are placed on the map
        radius = map_radius,
        popup = resort["name"], # This code displays the name of the resort when clicking on it's circle on the map
        color="black",             # Black border around the circle ensure greater visibility
        weight=2,                  # Border thickness
        fill=True,                 # We want to fill the cirlces with color
        fill_color=color_circle,   # The fill color depens on the probability of the snow prediciton (see code block above)
        fill_opacity=1.0    
        ).add_to(map)

    folium_static(map, width=None, height=600) # This code ensures the width and height of the map when displayed later on

    # Map legend: created by ChatGPT (OpenAI), model GPT-6, at Noah's request; reviewed and adjusted by Noah. See GENAI_LOG.md.
    st.subheader("Map legend")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown("🟢 **High chance**")
        st.caption("70% or higher")

    with col2:
        st.markdown("🟠 **Medium chance**")
        st.caption("30% to below 70%")

    with col3:
        st.markdown("🔴 **Low chance**")
        st.caption("Below 30%")

    with col4:
        st.markdown("⚪ **No prediction**")
        st.caption("No prediction available")

    with col5:
        st.markdown("🔵 **Selected resort**")
        st.caption("Currently selected ski resort")

    st.caption("⭕ The size of each circle represents the total piste length (km) of the ski resort. Larger circles mean more piste kilometres.")
    return None 

    
def show_resort_snow_check(resort, chance, average, snow_depth, start_date):
    """
    Goal:
        Display the selected ski resort's information and estimate the chance
        of a good ski week for the selected holiday dates.

    Input:
        resort:      The selected ski resort and its information.
        chance:      The probability of a good ski week predicted by our model.
        average:     The historical average probability of a good ski week.
        snow_depth:  Historical daily snow depth measurements from MeteoSwiss.
        start_date:  The first day of the selected holiday week.

    Website:
        Shows the resort's total piste kilometres, number of lifts, altitude,
        piste distribution, model probability and historical average.
        Also displays a line chart comparing the average snow depth of the
        selected holiday week across previous years.

    Returns:
        Nothing. The function displays the information directly in Streamlit.
    """

    # Resort snow check: first version created by ChatGPT (OpenAI), model GPT-6; reviewed and revised by Noah, who corrected errors, adjusted the content, and removed unwanted elements. See GENAI_LOG.md.

    # Show general information about the ski resort.
    st.subheader(f"Information about {resort['name']}")

    column_1, column_2, column_3 = st.columns(3)

    column_1.metric("Total piste km", f"{resort['piste_km_total']:.1f} km")
    column_2.metric("Number of lifts", resort["lifts"])
    column_3.metric(
        "Altitude",
        f"{resort['base_altitude_m']}–{resort['summit_altitude_m']} m"
    )

    piste_figure = go.Figure()

    piste_figure.add_trace(go.Bar(
        x=["Blue", "Red", "Black"],
        y=[
            resort["piste_km_blue"],
            resort["piste_km_red"],
            resort["piste_km_black"]
        ],
        marker_color=["blue", "red", "black"],
        showlegend=False
    ))

    piste_figure.update_layout(
        title="Piste kilometres by difficulty",
        xaxis_title="Piste difficulty",
        yaxis_title="Kilometres"
    )

    st.plotly_chart(piste_figure, use_container_width=True)

    # Check whether this resort has a measurement station and a model prediction.
    station_code = resort.get("station_code")

    if pd.isna(station_code):
        st.info(
            "No snow measurement station is assigned to this resort, "
            "so no forecast is available."
        )
        return

    if chance is None or pd.isna(chance):
        st.info(
            "No prediction is available for this resort because its station "
            "was unable to be used for training the model."
        )
        return

    # Show the model chance and the historical average next to each other.
    st.subheader(f"Snow check for {resort['name']}")

    chance_column, average_column = st.columns(2)

    with chance_column:
        st.metric("Chance of a good ski week", f"{chance:.0%}")
        st.progress(float(chance))

    with average_column:
        if average is None or pd.isna(average):
            st.metric("Historical average", "Not available")
        else:
            st.metric("Historical average", f"{average:.0%}")

    # Select the daily snow measurements for this resort's station.
    station_data = snow_depth[
        snow_depth["station_code"] == station_code
    ].copy()

    station_data["date"] = pd.to_datetime(
        station_data["date"], errors="coerce"
    )
    station_data = station_data.dropna(subset=["date"])


    # Compare the average snow depth for the selected week in earlier years.
    historical_years = sorted(
        [
            year for year in station_data["date"].dt.year.unique()
            if year < start_date.year
        ],
        reverse=True
    )[:5]

    historical_averages = []

    for year in historical_years:
        historical_start = pd.Timestamp(
            year=int(year),
            month=start_date.month,
            day=start_date.day
        )

        historical_dates = pd.date_range(
            historical_start,
            periods=GOOD_WEEK_DAYS,
            freq="D"
        )

        # Get the snow depth for all seven days of this historical week.
        daily_snow = (
            station_data[station_data["date"].isin(historical_dates)]
            .drop_duplicates(subset=["date"])
            .set_index("date")["snow_depth_cm"]
            .reindex(historical_dates)
        )

        # Only compare years with measurements for all seven days.
        if daily_snow.notna().all():
            historical_averages.append({
                "year": int(year),
                "average_snow": daily_snow.mean()
            })

    # Create one point per year and connect the points with a line.
    figure = go.Figure()

    if historical_averages:
        historical_chart_data = pd.DataFrame(historical_averages)
        historical_chart_data = historical_chart_data.sort_values("year")

        figure.add_trace(go.Scatter(
            x=historical_chart_data["year"],
            y=historical_chart_data["average_snow"],
            mode="lines+markers",
            name="Average snow depth",
            marker=dict(size=10)
        ))

        # Add the minimum snow depth that defines a good ski week.
        figure.add_hline(
            y=GOOD_SNOW_CM,
            line_dash="dash",
            annotation_text=f"Good snow threshold: {GOOD_SNOW_CM} cm"
        )

        figure.update_layout(
            title="Average snow depth by year",
            xaxis_title="Year",
            yaxis_title="Average snow depth (cm)",
            xaxis=dict(
                tickmode="linear",
                dtick=1
            )
        )

        st.plotly_chart(figure, use_container_width=True)

    else:
        st.info(
            "There are no complete historical snow measurements "
            "available for these dates."
        )


# Label cache: written by Claude Code (Anthropic), model Claude Opus 5.5, at Fabio's request. See GENAI_LOG.md.
@st.cache_data  # Remember the labels, so they are only calculated once instead of on every click
def get_labels(snow_data):
    """Good-week labels for the loaded snow data (label_good_weeks takes about 40 s, so we cache it)."""
    return label_good_weeks(snow_data)



def show_holidayplanner():
    st.title("🎿 Holidayplanner")

    st.subheader(" This page helps you plan your Skiing trip based on the probability of great snow circumstances")

    # With the previously defined show_sidebar function we store the user's filter in these variables, which we use later on
    starting_place, possible_cantons, max_travelminutes, travel_date_start, travel_date_end = show_sidebar()

    # Load relevant data
    stations = load_stations()
    resorts = load_resorts()

    # Link the resorts to stations
    resorts = link_stations_to_resorts(resorts, stations)

    # Load snow measurements 
    relevant_station_codes = resorts["station_code"].dropna().unique()

    snow_data_list = []

    # Creation of the progress bar, so that the user's see that the programm is working and did not freeze
    progress_bar = st.progress(0)

     # Snow data loading loop: written by ChatGPT (OpenAI), model GPT-6, at Noah's request; reviewed by Noah. See GENAI_LOG.md.
    for i, station_code in enumerate(relevant_station_codes):

        station_snow = load_snow_depth(
            station_code,
            "2015-01-01",
            "2026-04-30"
        )

        if station_snow is not None and not station_snow.empty:
            snow_data_list.append(station_snow)

        progress_bar.progress((i + 1) / len(relevant_station_codes))

    progress_bar.empty()

    # Create good-week labels. Written by ChatGPT (OpenAI), model GPT-6, at Noah's request; reviewed by Noah. See GENAI_LOG.md.
    if len(snow_data_list) == 0:
        st.error("No snow measurement data could be loaded.")
        st.stop()

    snow_data = pd.concat(snow_data_list, ignore_index=True)

    labels = get_labels(snow_data)  # cached: only slow on the first visit

    if labels.empty or labels["good_week"].notna().sum() == 0:
        st.error("There is not enough valid snow data to train the model.")
        st.stop()

    # Train the machine learning model
    model = train_model(labels, stations)

    # Apply the user's filter
    filtered_resorts = filter_resorts(resorts, possible_cantons, starting_place, max_travelminutes)

    # Calculate chances for the selected holiday week. Written by ChatGPT (OpenAI), model GPT-6, at Noah's request; reviewed by Noah. See GENAI_LOG.md.
    chances = None

    if travel_date_start is not None and travel_date_end is not None:

        if (
            (travel_date_end - travel_date_start).days == 6
            and travel_date_start.month in SEASON_MONTHS
            and travel_date_end.month in SEASON_MONTHS
        ):

            chances = predict_resorts(
                model,
                filtered_resorts,
                travel_date_start,
                travel_date_end
            )


  # Display the amount of resorts that match the filters out of all resorts in our data
    st.write(
        f"{len(filtered_resorts)} of {len(resorts)} resorts match your filters."
    )

    # Create a placeholder for the map, so it can be displayed above the resort selection.
    # The following connection between the selection of a skiresort and the colour changing to blue has been written by ChatGPT (OpenAI), 
    # model GPT-6, at Noah's request; reviewed by Noah. See GENAI_LOG.md.
    map_placeholder = st.empty()

    selected_resort_name = None
    # Let the user choose one resort for a detailed snow check, but only after valid dates are selected.
    if chances is not None and not filtered_resorts.empty:
        st.subheader("Analyze a specifc resort more precisely")

        selected_resort_name = st.selectbox(
            "Choose a ski resort for the more detailed view (the table below may help)",
            filtered_resorts["name"].tolist(),
            index=None,
            placeholder="Select a ski resort"
        )

        if selected_resort_name is not None:
            selected_resort = filtered_resorts[
                filtered_resorts["name"] == selected_resort_name
            ].iloc[0]

            # Find this resort's prediction and calculate its historical comparison.
            selected_prediction = next(
                (
                    item for item in chances
                    if item["resort_id"] == selected_resort["resort_id"]
                ),
                None
            )

            selected_chance = (
                None if selected_prediction is None
                else selected_prediction["probability"]
            )

            selected_station = selected_resort["station_code"]

            if pd.isna(selected_station):
                selected_average = None
            else:
                selected_average = historical_average(
                    labels,
                    selected_station,
                    travel_date_start.month,
                    travel_date_start.day,
                    travel_date_start.year
                )

            show_resort_snow_check(
                selected_resort,
                selected_chance,
                selected_average,
                snow_data,
                travel_date_start
            )

    # Display the map, even if no resort has been selected.
    with map_placeholder.container():
        show_map(filtered_resorts, chances, selected_resort_name)

    # Create one table with all resort information.
    if chances is not None:
        table_resorts = rank_resorts(filtered_resorts, chances)
    else:
        table_resorts = filtered_resorts.copy()
        table_resorts["probability"] = None

    # Select for the table
    display_table = table_resorts[
        ["name", "probability", "canton", "piste_km_total", "lifts"]
    ].rename(columns={              # As the original names of the columns in the raw data are not "nice", we need to rename them in the following
        "name": "Ski resort",
        "probability": "Snow probability",
        "canton": "Canton",
        "piste_km_total": "Total piste km",
        "lifts": "Number of lifts"
    })

    # Display the table without row numbers.
    st.subheader("See data for all resorts matching your filters below")
    st.dataframe(
        display_table,
        hide_index=True,
        column_config={
            "Snow probability": st.column_config.NumberColumn(
                "Snow probability",
                format="percent"
            )
        }
    )




# =============================================================================
# AI USAGE DECLARATION - SECTION 5: THE TWO "ABOUT" TABS (Fabio)
# =============================================================================
# Tool and model: Claude Code (Anthropic), model Claude Opus 5.5.
# Full details (date, what we asked, what we used, what we changed): see GENAI_LOG.md.
#
# How AI was used, per function:
# load_model_results(), show_about_model(), show_about_us():
#   The assistant wrote a first draft at Fabio's request. Fabio reviewed it line by line, decided
#   what stays (e.g. the chart and the Brier score as proof for our model), and fixed the errors himself.
# =============================================================================

# The file where the walk-forward results of test_model() are saved (see model_results_maker.py).
# The page only reads this file, because running test_model() on every click would take far too long.
MODEL_RESULTS_PATH = "model_results.csv"
def load_model_results():
    """
    Goal:     Read the saved results of test_model(), so the website never has to train the model again.
    Website:  Not visible directly. Feeds the "About our model" tab.
    Returns:  the results table (one row per test year), or None if the file does not exist yet
    """
    # No cache here on purpose: the file is tiny, and without a cache the page shows new results
    # as soon as Julian saves them. If the file does not exist yet, we return None, so the page can
    # show a friendly warning instead of crashing.
    try:
        return pd.read_csv(MODEL_RESULTS_PATH)
    except FileNotFoundError:
        return None


def show_about_model(results):
    """
    Goal:     Explain our model to users and graders.
    Input:    the results table from test_model()
    Website:  The "About our model" tab: data sources, what a good week is, inputs, results chart.
    Returns:  nothing
    """
    st.title("📊 About our model")

    # What we predict. We take the numbers from Section 0, so the text always matches the settings.
    st.header("What we predict")
    st.write(
        f"Snow-Proof estimates the chance of a good ski week at a Swiss ski resort. "
        f"We call a week good when the measured snow depth at the weather station next to the resort "
        f"is at least {GOOD_SNOW_CM} cm on average over {GOOD_WEEK_DAYS} days in a row. "
        f"If even one day of the week has no measurement, we do not count the week at all, "
        f"because we cannot say for sure whether it was good. "
        f"We only look at the ski season from December to April.")

    # Data sources. Only the sources the app really uses today are listed here.
    st.header("Data sources")
    st.markdown(
        "- **MeteoSwiss Open Data**: the weather stations and their daily measured snow depth. "
        "This is the only data our model learns from.\n"
        "- **swisstopo**: the coordinates and summit heights in our list of ski resorts.\n"
        "- **transport.opendata.ch**: the travel time by public transport to each resort.\n"
        "- **OpenStreetMap**: the background of the map. Map data © OpenStreetMap contributors.")

    # The inputs of the model, in plain words, plus the promise that we do not use future information.
    st.header("What the model looks at")
    st.markdown(
        "- **The weather station** next to the resort, because every place has its own snow pattern.\n"
        "- **The altitude of the station**, because higher places usually keep their snow longer.\n"
        "- **The month and the day** your holiday starts, because snow builds up in winter and melts in spring.")
    
    st.write(
        "The model only uses information that is known before your holiday starts, so the real weather "
        "of your holiday week is never an input. As a result, the chance is an honest look into the "
        "future and not a hidden copy of the answer.")

    # Which model we use and why (based on train_model() in Section 3).
    st.header("Which model and why")
    st.write(
        "We use a random forest, which is a group of 100 small decision trees that vote together. "
        "We chose it because it can learn patterns that are not a straight line, for example that snow "
        "is reliable above a certain altitude and only in the middle of the season. "
        "We kept each tree small, so the model learns general patterns instead of memorising single weeks.")

    # How good the model is. First the explanation, then the numbers and the chart.
    st.header("How good is it")
    st.write(
        "We test the model with walk-forward testing. In every round, the model only learns from the "
        "years before a test year, and then it predicts the weeks of that test year, which it has never seen. "
        "This is the same situation as in real life, because we also cannot learn from the future. "
        "In each round we compare the model with the historical average, which simply asks how often "
        "this time of the season was good at this station in earlier years.")
    
    st.write(
        "We measure the quality with the Brier score. It compares each predicted chance with what really "
        "happened, so a model that says 90% for a week that turns out good gets a small error. "
        "A lower Brier score is better, and 0 would be a perfect model.")

    # If the results file is missing, we stop here with a friendly message instead of an error.
    if results is None or results.empty:
        st.warning(
            "The test results are not available yet. As soon as the model has been tested, "
            "the numbers and the chart will appear here."
        )
        return

    # Average over all rounds, so the reader gets one simple number per method.
    model_brier = results["rf_brier"].mean()
    baseline_brier = results["baseline_brier"].mean()
    model_accuracy = results["rf_accuracy"].mean()

    # Key numbers side by side. delta_color="inverse" shows a lower (better) Brier score in green.
    column_1, column_2, column_3 = st.columns(3)
    column_1.metric(
        "Brier score of our model (lower is better)",
        f"{model_brier:.3f}",
        delta=f"{model_brier - baseline_brier:+.3f} vs. historical average",
        delta_color="inverse",
    )
    column_2.metric("Brier score of the historical average", f"{baseline_brier:.3f}")
    column_3.metric("Accuracy of our model", f"{model_accuracy:.0%}")

    # The chart: one pair of bars per test year, so the reader can compare both methods round by round.
    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=results["test_year"].astype(str),
        y=results["rf_brier"],
        name="Our model",
    ))
    figure.add_trace(go.Bar(
        x=results["test_year"].astype(str),
        y=results["baseline_brier"],
        name="Historical average",
    ))
    figure.update_layout(
        barmode="group",
        title="Brier score per test year (lower is better)",
        xaxis_title="Test year",
        yaxis_title="Brier score",
    )
    st.plotly_chart(figure)

    # One honest sentence that is calculated from the results, so it stays true when the numbers change.
    rounds_won = (results["rf_brier"] < results["baseline_brier"]).sum()
    st.write(
        f"Our model had a lower Brier score than the historical average in {rounds_won} of "
        f"{len(results)} test years."
    )

    # The full table for readers who want every number. It is hidden by default to keep the page short.
    with st.expander("Show the full results table"):
        st.dataframe(results)

    # Limitations. Honest points, so nobody mistakes the chance for a promise.
    st.header("Limitations")
    st.markdown(
        "- **Station versus slope**: we measure snow at one weather station near the resort, "
        "so the snow on the slopes can be deeper or thinner than at the station.\n"
        "- **Short records**: we train on winters since 2015, so a few unusual winters can have "
        "a large effect on the result.\n"
        "- **A chance is not a guarantee**: a chance of 80% still means that about one week in five "
        "is not good, because nobody can know the weather months in advance."
    )


def show_about_us():
    """
    Goal:     Who we are and why we built Snow-Proof.
    Website:  The "About us" tab.
    Returns:  nothing
    """
    st.title("👥 About Snow-Proof")

    # 1. The problem we solve (Requirement 1: problem clearly stated).
    st.header("Why Snow-Proof")
    st.write(
        "Many people book their ski holiday months in advance, but nobody knows then whether there will "
        "be enough snow. As a result, families and groups often pay for a week with brown slopes or closed runs. "
        "Snow-Proof uses years of real snow measurements to show how likely a good ski week is at each "
        "Swiss resort, so you can choose the resort and the week with the best chance before you book."
    )

    # 2. The team, one line per person (from the Contribution Matrix in CONTRIBUTIONS.md).
    st.header("The team")
    st.write("We are five students at the University of St. Gallen (HSG).")
    st.markdown(
        "- **Fabio Nänni**: project management, code structure, integration and testing\n"
        "- **Nico Nänni**: snow and weather data, database and ski resort information\n"
        "- **Julian Keller**: model training and evaluation\n"
        "- **Jan Keller**: address search, travel times, holiday filters and resort ranking\n"
        "- **Noah Ackermann**: user interface, map and charts"
    )

    # 3. How we used AI (Requirement 7). We write this text ourselves, so it stays a placeholder for now.
    st.header("How we used AI")
    # TODO [EVERYONE | GenAI reflection]
    # Write our own honest reflection here: what AI helped with, where it was wrong, what we learned.
    # Use GENAI_LOG.md as the source.
    st.info("This section is coming soon.")


# =============================================================================
# SECTION 6: THE PAGE: PUTTING IT TOGETHER (Noah, Task 10; Fabio, Task 12)
# Website part: the navigation and the order of everything on each page. This is the code that actually runs.
# =============================================================================

# TODO [FABIO | Task 12]
# Goal:      On the Holidayplanner, train the model once, and when the user has chosen valid dates,
#            show the chance per resort (predict_resorts) and the ranked list (rank_resorts).
# Done when: a user can pick a resort, enter dates and see the chance, without errors.

# The following section codes the overall user interface. Each Subsite of the overall website is divided by if page == xy
st.set_page_config(page_title="Snow-Proof", page_icon="🏔️", layout="wide")

st.sidebar.title("🏔️ Snow-Proof")
st.sidebar.caption("Your Swiss Snow Advisor")

st.sidebar.divider()

page = st.sidebar.radio(
    "Subsite-navigation",
    [
        "🏠 Home",
        "🎿 Holidayplanner",
        "📊 About our model",
        "👥 About Us"
    ],)

# Here we code the landing page
if page == "🏠 Home":

    st.title("Welcome to Snow-Proof 🏔️")

    st.subheader(
        "Enjoy Skiing in Switzerland by optimizing the planning of your trip."
    )

    # Home text ("The problem" and "How to use"): content written by Fabio, wording improved by Claude Code (Anthropic), model Claude Opus 5.5, at Fabio's request. See GENAI_LOG.md.
    # The problem our app solves (Requirement 1), stated on the first page every user sees.
    st.header("The problem")
    st.write(
        "Most people book their ski holiday months in advance, but nobody knows then whether there will "
        "be enough snow. Snow-Proof uses years of real snow measurements from MeteoSwiss to show how likely "
        "a good ski week is at each Swiss resort, so you can pick the resort and the week with the best "
        f"chance before you book. A good ski week means at least {GOOD_SNOW_CM} cm of snow on average "
        f"over {GOOD_WEEK_DAYS} days in a row."
    )

    # A short guide, so a new user knows where to start.
    st.header("How to use Snow-Proof")
    st.markdown(
        "1. Open the **Holidayplanner** in the menu on the left.\n"
        "2. Optional: enter your hometown, the cantons you like and how long you want to travel.\n"
        "3. Choose your holiday week (7 days between December and April).\n"
        "4. Look at the resorts on the map and compare them.\n"
        "5. Read **About our model** to see how we calculate the chance and how good it is."
    )


# Here we use the show_holidayplanner function to display the map, relevant data, graphs and so
if page == "🎿 Holidayplanner":
    show_holidayplanner()


# Here we code the "About our model" section. It reads the saved test results instead of training the model.
if page == "📊 About our model":
    results = load_model_results()
    show_about_model(results)

# Here we code the "About Us" section
if page == "👥 About Us":
    show_about_us()
