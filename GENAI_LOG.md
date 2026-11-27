# GenAI log

We log every use of generative AI here: what we asked, what we used, and what we changed ourselves.
This is part of our grade (requirement 7) and of the video.

## Starting point

We used Claude Code to generate the starting structure of the project: the sections of `streamlit_app.py`, the
function names, docstrings and TODO placeholders, the documentation templates, and a clickable UI prototype with mock data (branch
`ui-prototype`) as a visual reference. All logic behind the TODOs is written by us.

## Log

| Date | Person | Tool | What we asked | What we used | What we changed ourselves |
|---|---|---|---|---|---|
| 22.10. to 24.10.2026 | Team | Claude Code | Project structure, UI prototype, then simplified to one file with placeholders only | one-file skeleton (branch `skeleton-one-page`), docs templates, prototype as visual reference | |
| 25.10.2026 | Nico | Claude Code | Explain the MeteoSwiss data and the pandas tools for load_stations, and review my code | Explanations and review only | Wrote all of load_stations myself |
| 25.10.2026 | Nico | Claude Code | Explain the MeteoSwiss daily files and the pandas tools for load_snow_depth, and review my code | Explanations and review only | Wrote all of load_snow_depth myself |
| 26.10.2026 | Nico | Claude Code | Explain how to set up the SQLite database and .gitignore, and review my code | Explanations and review only | Wrote init_database myself |
| 26.10.2026 | Nico | Claude Code | Explain how to save and read pandas tables with SQLite, and review my code | Explanations and review only | Wrote save_snow_depth and read_snow_depth myself |
| 26.10.2026 | Nico | Claude Code | Explain the download logbook (update_table) and give fill-in templates for mark_downloaded, needs_download and load_snow_depth; review my code | Explanations, templates with blanks, review | Filled in the logic and wrote download_snow_file myself |
| 26.10.2026 | Nico | Claude Code | Collect the data for `resorts.csv` (20 resorts): coordinates from the swisstopo search API, summit heights from the swisstopo height API where the top lift reaches a named peak (7 resorts), other piste km, lifts and altitudes from web searches | The whole `resorts.csv`, as a first version until we compute piste km and lifts from OpenStreetMap; each row cites its sources | Chose the approach (hand-made list first, OpenStreetMap later) and which resorts to include |
| 26.10.2026 | Nico | Claude Code | Explain how to match stations to resorts (rule options, distance formula, a column-based approach segment by segment); review my code | Explanations and review | Chose the rule, wrote measure_distance_km and link_stations_to_resorts myself |
| 26.10.2026 | Nico | Claude Code | Write load_weather (Open-Meteo Historical Weather API) because of a time budget | The whole function and the WEATHER_URL constant, cited in the source code | Reviewed and tested it |
| 27.11.2026 | Fabio | Claude Code | Read the repository and summarize what test_model() returns, which features the model uses and whether the results are saved anywhere; then draft show_about_model(), show_about_us() and the navigation for the two About tabs | A first draft of both functions, load_model_results() and the navigation blocks, plus a list of open points (the good-week definition in the code differs from our README, the results were not saved anywhere, the model does not beat the historical average on average) | Reviewed every line of the draft and decided what to keep: kept the model vs. historical average chart and the Brier score numbers after checking them against the grading criteria, rearranged and shortened the comments, integrated the code into streamlit_app.py and fixed the errors that came up while integrating (a duplicated function, wrong indentation, the missing check for absent results) |
| 27.11.2026 | Fabio | Claude Code | Run Julian's test_model() on ml_dataset_updated.csv on a copy of the project, to see the real results and how the page would look | The results table (Brier score and accuracy for 2020 to 2023), saved as model_results.csv, and screenshots of both pages as a preview | Checked that the numbers come from Julian's own test_model() without changes, decided to commit them so the page shows real results, and asked Julian to rerun the script himself to confirm them |
| 27.11.2026 | Fabio | Claude Code | Draft a small script that saves the test results, so the website only reads a CSV instead of training the model on every click | A first draft of the script and explanations of how to add, rename and commit files on GitHub | Chose to keep the script as a separate file instead of a function in Julian's section, renamed it to model_results_maker.py so it is listed next to model_results.csv, replaced a first version that could not run, and committed and tested both files on the shared branch |
| | | | | | |

## Reflection (for the video)

- What did GenAI help us with?
- Where was it wrong or not helpful?
- What did we learn by writing the logic ourselves?
