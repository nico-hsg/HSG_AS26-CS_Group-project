# Snow-Proof

Group project in *Fundamentals and Methods of Computer Science for Business Studies* (HSG, HS 2026).

## The problem

Most people book their ski holiday months in advance, but nobody knows then whether there will be enough snow.
Snow-Proof is a Streamlit web app that shows how likely a **good ski week** is at 20 Swiss ski resorts (17 of them with a prediction; three have no usable weather station), so you can
choose the resort and the week with the best chance before you book. A good ski week means at least 50 cm of
measured snow depth on average over 7 days in a row, at the MeteoSwiss station next to the resort. The chance comes
from **our own machine learning model**, which we always compare with the simple historical average.

## What the app does

| Page | What you can do |
|---|---|
| Home | Read what Snow-Proof is for and how to use it |
| Holidayplanner | Filter the resorts by canton and by travel time by public transport from your nearest train station, and choose the first day of your holiday week. The map colors each resort by its chance of a good ski week, and a table ranks them. Choose a resort in the dropdown for its snow check: piste km by difficulty, the chance next to the historical average, and the snow depth of the same week in past years |
| About our model | See how the model works, how we tested it, and how it compares with the historical average (chart and table) |
| About us | The team and how we used AI |

## Run it on your computer

You need Python 3.12 and an internet connection. Open a terminal in the project folder.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run streamlit_app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. The first time the snow data is needed, the app downloads it from MeteoSwiss and
saves it in a local SQLite database (`snowproof.db`). This can take a few minutes. After that, the app reads the saved
data and only downloads what is new.

## Files

| File | What it contains |
|---|---|
| `streamlit_app.py` | The app: settings, good-week labels, the model, filters, and all pages |
| `data.py` | Loading the data from the APIs, and the SQLite database |
| `resorts.csv` | Our list of 20 ski resorts (coordinates, altitudes, piste km, lifts), with a source for every row |
| `experiments/` | Our archived machine learning experiments, model comparisons, historical datasets, and instructions to reproduce the results (see `experiments/README.md`) |
| `model_results_maker.py` | Runs the model test once and saves the results to `model_results.csv` |
| `model_results.csv` | The saved test results, shown on the "About our model" page |
| `requirements.txt` | The Python packages the app needs |
| `CONTRIBUTIONS.md` | Our Contribution Matrix: who worked on which task |
| `GENAI_LOG.md` | How we used AI tools |

## How the code is organised

`streamlit_app.py` is split into sections, in the order the app needs them. Section 1 is in `data.py`.

| Section | Owner | Part of the website |
|---|---|---|
| 0 Settings | Fabio | the rules: 50 cm, 7 days, December to April |
| 1 Getting the data (`data.py`) | Nico | nothing visible, everything is built on it |
| 2 Good-week labels | Nico + Julian | nothing visible, the "answer" the model learns from |
| 3 Machine learning model | Julian (+ Jan) | the chance of a good week, the "About our model" page |
| 4 Location, travel, filters | Jan | sidebar filters, travel time, ranked list |
| 5 What the user sees | Noah (+ Jan) | sidebar, map, resort card, snow check |
| 5 The two "About" pages | Fabio (+ Julian) | "About our model" and "About us" |
| 6 Putting it together | Noah + Fabio | navigation and the order of everything on each page |

## Data and APIs

| Source | How we get it | What we use it for |
|---|---|---|
| MeteoSwiss Open Data | API (CSV files), saved in SQLite | Weather stations and their daily measured snow depth |
| swisstopo | Search and height API, once, for `resorts.csv`; map tiles (WMTS) | Coordinates and summit heights of the resorts, and the background of the map (© swisstopo) |
| transport.opendata.ch | API | Travel time by public transport to each resort |

## The model

A random forest predicts the chance of a good ski week from four inputs: the weather station, its altitude, and the
month and day the week starts. We test it with walk-forward testing: for each test year from 2020 to 2023, the model
only learns from the years before and predicts the year it has never seen. In each round we compare it with the
historical average of the same station and time of the season, using the Brier score (lower is better). To repeat the
test after a change to the model, run `.venv\Scripts\python model_results_maker.py` (macOS / Linux:
`.venv/bin/python model_results_maker.py`). 

We chose the Random Forest after testing simpler models, including logistic regression, and comparing them with historical averages. It performed better than logistic regression in our early experiments, but historical baselines were sometimes better in later tests. We kept the Random Forest to meet the course's machine learning requirement and documented these limitations and comparisons in `experiments/README.md`.

## Team and AI use

Each team member's contributions are in `CONTRIBUTIONS.md`. Every use of generative AI is listed in `GENAI_LOG.md`, and
where AI helped write code, a declaration at the top of the file or section says how.
The reference list for these AI tools (APA 7) is at the end of the log in `GENAI_LOG.md`.

AI usage declaration for this file: Claude Code (Anthropic), model Claude Opus 5.5, rewrote this README at Fabio's
request; the team checked it against the app. See `GENAI_LOG.md`.
The paragraph on the choice of the Random Forest model in the "The model" section was written with assistance from ChatGPT (OpenAI), model GPT-6, at Julian's request. Julian reviewed the wording and checked it against the documented ML experiments and their limitations. See `GENAI_LOG.md` for details.
