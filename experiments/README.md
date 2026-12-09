# Snow-Proof — Machine Learning Development and Reproduction

> **Development archive | November 2026**  
> This folder documents the development of Snow-Proof's historical snow-reliability model. It preserves exploratory experiments, unsuccessful approaches, intermediate datasets and scripts used to recreate them. Some short interactive experiments were not retained as standalone numbered code blocks; Section 11 identifies these gaps explicitly. It is **not** the source of the live Streamlit user interface.

**AI assistance disclosure:** The machine learning development documented in this archive was carried out with extensive assistance from ChatGPT (OpenAI). ChatGPT generated substantial parts of the Python code, experimental tests, data-processing procedures and technical explanations. Julian guided the work through follow-up questions, executed the generated code locally in VS Code, shared results and errors, and discussed findings and limitations with ChatGPT. The historical experiments were later archived and checked for reproducibility with further AI assistance.

This README was also drafted with ChatGPT and iteratively reviewed and refined section by section, using the archived code, experimental results and original development conversations. Julian reviewed the document, questioned unclear or inconsistent statements, and worked with ChatGPT to correct and clarify the documentation. Detailed AI usage is recorded in the project's `GENAI_LOG.md` and in the relevant Python source files.

## Contents

1. [Purpose and key findings](#1-purpose-and-key-findings)
2. [Data sources and the good-week definition](#2-data-sources-and-the-good-week-definition)
3. [How the dataset was developed](#3-how-the-dataset-was-developed)
4. [From first models to the selected Random Forest](#4-from-first-models-to-the-selected-random-forest)
5. [Validation, baselines and critical findings](#5-validation-baselines-and-critical-findings)
6. [Prediction functions and Streamlit integration](#6-prediction-functions-and-streamlit-integration)
7. [Updating the dataset through winter 2025/26](#7-updating-the-dataset-through-winter-202526)
8. [Files and data lineage](#8-files-and-data-lineage)
9. [How to reproduce the experiments](#9-how-to-reproduce-the-experiments)
10. [Limitations and interpretation](#10-limitations-and-interpretation)
11. [Test-by-test navigation](#11-test-by-test-navigation)

---

## 1. Purpose and key findings

Snow-Proof estimates the **historical probability of a good seven-day ski week** for a resort or associated snow measurement station, using historical snow depth, station elevation and calendar information. It is a statistical estimate of historical reliability, **not** a seven-day weather forecast and **not** a guarantee of skiable pistes.

The work proceeded through data-quality checks, target-label construction, simple comparison methods (baselines), logistic regression, Random Forest models, additional measurement stations, new features, time-aware validation and integration with the Streamlit app. Models that performed worse were retained as evidence of the decision-making process.

**Main findings:**

- The original reproducible 19-station Random Forest achieved **82.58% accuracy** and **0.1273 Brier score** on its documented validation split (17,870 training and 5,068 validation examples; `ml_experiments.py`, Test 1; `test_labels.py`, Test 56).
- Its performance varied substantially between evaluation years. **A Random Forest did not consistently beat a well-designed historical baseline**, particularly in 2020–2022 against the rolling ±14-day baseline (Tests 70–72; `ml_experiments.py`, Tests 2–5).
- Adding *historical monthly snow depth* as a model feature increased accuracy in one experiment but **worsened probability quality**: Brier **0.1344 → 0.1452** on the comparison in Test 66. The two approaches did not necessarily use the exact same rows as the main model, so these results should not be mistaken for a universal ranking of all configurations.
- Extending the training history back to 2000 did **not** consistently improve Random Forest performance. Across the 2020–2023 comparisons, starting in 2015 had the lowest average Brier among the three start years tested: **0.1360** versus **0.1379** (2010) and **0.1400** (2000) (`ml_experiments.py`, Test 28).
- A separate later evaluation on **2024–2025** reported **90.09% accuracy / 0.0972 Brier** for the Random Forest versus **86.35% / 0.1013 Brier** for its selected baseline (`ml_experiments.py`, Test 33). This is a *different evaluation period*, not a replacement for the less favourable development-year results.

### Reading the metrics

- **Accuracy**: proportion of correctly classified good/bad weeks using a decision threshold; a high score can still conceal poor probability estimates.
- **Brier score**: mean squared difference between the predicted probability and the binary outcome (0 or 1). **Lower is better.** Since the app displays probabilities, this is particularly important.
- **Baseline**: a simpler method, such as the historical frequency of good weeks at a station. An ML model is only an improvement if it performs better than a meaningful baseline under comparable conditions.

## 2. Data sources and the good-week definition

### Where the raw data came from

The project's `data.py` retrieves daily snow-depth measurements from **MeteoSwiss Open Data** and caches them in a local **SQLite** database, `snowproof.db`. The database includes:

- `snow_depth_table`: `station_code`, `date`, `snow_depth_cm`.
- `update_table`: records when individual historical or recent station files were downloaded, avoiding unnecessary repeat downloads.

This data-loading and caching infrastructure is part of the shared project, principally developed in Nico's data work. The experiments use it to retrieve and transform daily measurements. The database file itself is excluded from version control by `*.db` in `.gitignore`; the **code** that creates and uses SQLite remains in `data.py`.

For the experiment archive we therefore supply a **fixed CSV snapshot of the relevant daily measurements** and let the reproduction runner rebuild a *separate temporary* SQLite database. This makes historical runs independent of the user's personal cache and later changes to source downloads. It does not replace the normal app's data-management mechanism.

### Definition of a good week

For **seven consecutive calendar days**, the average of the seven daily snow-depth measurements must be **at least 50 cm**. A good week is labelled `1`; otherwise it is labelled `0`. The rule applies to seven-day windows **fully inside the December–April ski season**. Incomplete weeks, missing daily observations and gaps in dates must not be silently treated as valid measurements (`test_labels.py`, Tests 1–9).

For example, the seven Davos measurements `[70, 67, 61, 59, 77, 75, 71]` yield an average above 50 cm, so the example is labelled `1`. The algorithm assesses **every possible consecutive seven-day window**, not only calendar weeks beginning on Monday.

**Important distinction:** The seven-day average and 50 cm threshold were chosen by the team as a practical project rule, rather than derived from a validated scientific threshold. Snow depth alone cannot determine piste grooming, open lifts, weather, avalanche safety or actual skiing conditions.

### From daily records to a model-ready table

Each valid weekly label is associated with station identity and calendar/elevation features. The preserved original training CSV has these columns:

| Column | Meaning |
| --- | --- |
| `station_code` | Measurement-station identifier (e.g. `DAV`) |
| `week_start` | Start date of the seven-day period |
| `year` | Start year |
| `good_week` | Target: `1` or `0` |
| `altitude_m` | Station altitude in metres |
| `month` | Month of week start |
| `day` | Day of month of week start |

The selected Random Forest uses `altitude_m`, `month`, `day` and `station_code` as **features**. `station_code` is encoded using `OneHotEncoder(handle_unknown="ignore")` in the reproducibility script. `good_week` is the value the model learns to predict. Daily snow depths are used to **build the target labels**; they are not simply fed in as future snow measurements for a long-range prediction.

### Avoiding future information

A major methodological requirement is to train only on observations that would have been available **before** a historical test period. The later experiments define training weeks by their **ending date**, so a week crossing into the test year is not used for training. Evaluation weeks also have to fit fully inside the year being tested. Station codes not seen in training are excluded from the corresponding year-specific evaluation (`ml_experiments.py`, `split_data_by_year`).

This reduces future-data leakage. However, consecutive seven-day windows overlap substantially; therefore individual examples are **not statistically independent**. Chronological evaluation is more meaningful than casually mixing all weekly windows at random.

## 3. How the dataset was developed

### Step A — verify the target definition and the data (Tests 1–21; Test 19 performed interactively)

The first checks tested good weeks, bad weeks, incomplete seven-day periods and missing measurements with simple examples, then repeated the checks on actual MeteoSwiss readings from Davos. Further tests checked consecutive dates, historical probabilities using only past years, available stations, elevation and measurement coverage. An intermediate station check, referred to as Test 19 in the original development conversation, was run by changing the station selection in Test 18; it is not a separate block in the archived `test_labels.py` (see Section 11). This was necessary before training: a sophisticated model cannot compensate for an incorrectly constructed target.

### Step B — create the first training set (Tests 22–34)

The first model-ready table covered **five stations** and **7,235 examples** (`test_labels.py`, Test 22). A historical split of this early dataset produced **5,055 training**, **1,420 validation** and **700 test** examples (Test 23). These numbers belong to the **early five-station experiment**, not the later 19-station model.

Early logistic regression achieved **72.39% validation accuracy** and **0.1688 Brier**. Its initial constant-probability baseline scored **0.2534 Brier**, while a historical-probability comparison scored **0.1732** (Tests 24–27). Transforming the annual position into sine/cosine seasonality features **did not improve the logistic model** in the observed test: Brier changed from **0.1688 to 0.1737** (Tests 28–29). This is why the documentation does not assume every additional feature is useful.

The first Random Forest on these five stations reached approximately **75.49% accuracy**, **0.1626 Brier** (Test 30), an improvement in Brier over the first logistic regression. Its precision and recall were also investigated: **precision 0.613**, **recall 0.892**, **F1 0.726** (Test 31). Per-station results were uneven; a single overall accuracy did not explain every resort's reliability (Tests 32–34).

### Step C — expand station coverage (Tests 35–55)

The initial app-model training and resort-to-station mapping were explored (Tests 35–39). Laax/FLI and many additional stations were then checked for measurement availability, missing values and valid weekly windows (Tests 40–47). Some candidate stations had incomplete data and were not necessarily suitable for every modelling period. The extended working dataset reached **23,046 labelled examples across 19 stations**, with **17,870 training** and **5,068 validation** examples on the documented 2022–2023 split (Tests 46–50).

An important negative result appeared in Test 54: on an early 19-station comparison, a simple station baseline scored **0.1290 Brier**, better than the extended Random Forest's **0.1368**. The baseline also had slightly higher accuracy (**79.95% vs 79.34%**). This led to continued work rather than declaring the first expanded model successful. Adding stations by itself did not guarantee improvement.

### Step D — include station identity and compare methods (Tests 56–63)

The later Random Forest explicitly included the station identifier, alongside altitude and calendar features. Test 56 reported **82.58% accuracy**, **0.1273 Brier**, with 19 training stations. A seasonal historical baseline in Test 57 achieved **80.56% accuracy** and **0.1330 Brier** on the same overall validation set: in that comparison, the Random Forest improved on the baseline.

However, the per-station comparison in Test 61 was evenly divided: **Random Forest won at 9 stations, baseline at 9**. For example, the baseline performed better for Zermatt (`ZER`, Brier **0.0756** vs RF **0.1651**) and the RF better for Davos (`DAV`, **0.2527** vs baseline **0.2772**). The lesson is that the global improvement is not universal across stations.

Further quality checks showed why missing readings deserve attention. For `FIO`, Test 62 examined 3,287 records and found 2,193 valid snow-depth measurements and 1,094 missing readings. Test 63 showed these gaps were heavily seasonal. Missing observations should not be mistaken for snow-free days.

### Step E — try snow-depth history as an additional feature (Tests 64–67)

The experiments calculated historical average snow depth for matching periods and constructed it without using observations from the prediction year or the future (Tests 64–65). The feature was then added to another Random Forest experiment.

In Test 66, the old feature set achieved **77.64% accuracy / 0.1344 Brier**, while the new version achieved **78.99% accuracy / 0.1452 Brier**. Although accuracy rose, **probability quality deteriorated**. Test 67 also found the two variants each won at **9 stations**, rather than establishing a clear improvement. This is a reason **not** to present that feature as a demonstrated upgrade to the chosen model.

### Step F — check stability over time (Tests 68–73)

Year-by-year results, the balance of predicted versus actual good weeks and time-aware walk-forward evaluation were investigated. In Tests 70–72, each test year was evaluated with training data from earlier years only. The comparisons below are reproduced again in `ml_experiments.py`. The original 19-station `ml_dataset.csv` was saved in Test 73.

## 4. From first models to the selected Random Forest

The experiments considered several modelling ideas, rather than choosing Random Forest solely because it is more complex:

| Approach | Evidence | Interpretation |
| --- | --- | --- |
| Constant-probability rule | Early baseline Brier **0.2534** | Useful basic reference, but ignores station and season |
| Historical probability method | Early comparison Brier **0.1732** | A meaningful, simple competitor |
| Logistic regression | Early five-station Brier **0.1688** | Better than the first baselines in that test |
| Logistic regression + cyclic season features | Brier **0.1737** | Added seasonal representation did not help that comparison |
| Early five-station Random Forest | Brier **0.1626**, accuracy **75.49%** | Improved on the early logistic-regression probability result |
| Initial extended-station Random Forest | Brier **0.1368**, accuracy **79.34%** | Still worse than its station baseline (Brier **0.1290**) |
| Random Forest with station identity | Brier **0.1273**, accuracy **82.58%** | Improved on the seasonal baseline (Brier **0.1330**) in the documented validation split |

**Do not compare all rows as if they were the same benchmark.** The early models used different station subsets and/or evaluation samples. Comparisons are strongest when the same test explicitly uses matching observations and a matching cutoff.

**Why we kept an ML model despite stronger baselines.** Developing and applying a machine-learning model was part of the course project requirements. After discussing the comparisons with our coach, we understood that it did not have to outperform every baseline, provided the differences were investigated and presented transparently. We therefore retained a Random Forest as the project ML approach, while explicitly reporting where simpler methods performed better. The choice of Random Forest *among ML approaches* was informed by the early logistic-regression and Random Forest comparisons; the course requirement alone does not prove that Random Forest is the best method.

The reproduced Random Forest (`ml_experiments.py`, Test 1) uses:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    min_samples_leaf=20,
    random_state=42,
)
```

It encodes the station identifier with a `ColumnTransformer`/`OneHotEncoder` and passes through altitude, month and day. A controlled maximum depth and minimum leaf size restrict tree complexity; `random_state=42` makes the training procedure repeatable under the same environment and inputs. These parameters are the **documented reproduced configuration**, not evidence that every possible parameter combination was exhaustively tuned.

## 5. Validation, baselines and critical findings

### Walk-forward evaluation: 2020–2023

Each year is predicted using earlier years as training data. All values below come from the reproduced historical logs (`test_labels.py`, Tests 70–72; `ml_experiments.py`, Tests 2–5).

| Test year | Train examples | Test examples | RF accuracy | RF Brier | Station Brier | Monthly Brier | Rolling ±14-day Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020 | 12,749 | 2,447 | 88.43% | 0.1141 | 0.1286 | 0.1157 | **0.1103** |
| 2021 | 15,299 | 2,469 | 74.24% | 0.1739 | 0.1930 | 0.1582 | **0.1510** |
| 2022 | 17,870 | 2,465 | 89.94% | 0.1049 | 0.1295 | 0.0812 | **0.0784** |
| 2023 | 20,443 | 2,496 | 75.24% | 0.1510 | **0.1241** | 0.1913 | 0.1921 |

**Interpretation:** The RF beat the station baseline in 2020–2022, but **not in 2023**. Compared with the more specific rolling historical baseline, it performed **worse in 2020, 2021 and 2022**, but better in 2023. A strong performance claim therefore depends on which baseline, period and metric are being used. The table intentionally keeps these counterexamples visible.

### Seasonal and station-specific weaknesses

`ml_experiments.py`, Test 7 separated Brier scores by winter month. Illustrative results include **0.2728 for January 2021**, **0.0679 for December 2022** and **0.1784 for December 2023**. The model is less reliable in some months/years than a single aggregate score might suggest.

`test_labels.py`, Tests 58–61 looked at individual stations. Several very snow-reliable stations are easy for a historical rule to predict; stations with more variable conditions can be difficult for both approaches. The station-wise 9–9 split against the baseline is a particularly important limitation.

### Does more training history help? Tests 27–29

The additional `ml_dataset_extended.csv` stores valid historical weekly observations dating back to 2000, allowing **controlled comparison** of training-start years 2000, 2010 and 2015. For the RF, Test 28 reported these **mean results across 2020–2023**:

| Training start | Mean accuracy | Mean RF Brier |
| --- | ---: | ---: |
| 2000 | 81.76% | 0.1400 |
| 2010 | 80.78% | 0.1379 |
| 2015 | **81.96%** | **0.1360** |

The longest available history was **not automatically the best**. In the historical rolling-baseline comparison (Test 29), the mean Brier differences between history lengths were small and sometimes favoured a different start year. The extended dataset is therefore a documented investigation, not an automatic replacement for the app's chosen training period.

### Later evaluation on 2024 and 2025

`ml_experiments.py`, Tests 30–34 prepared a separate evaluation set of **5,056 observations across 18 stations** from 2024–2025. These are not simply added to the earlier training years before evaluating them.

| Test period | Examples | RF accuracy | RF Brier | Baseline accuracy | Baseline Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 | 2,621 | 88.06% | 0.1012 | 84.70% | 0.1060 |
| 2025 | 2,435 | 92.28% | 0.0928 | 88.13% | 0.0962 |
| **Combined** | **5,056** | **90.09%** | **0.0972** | **86.35%** | **0.1013** |

These results are encouraging, but **do not erase** the earlier walk-forward baseline comparisons. Different years have different snow conditions and label distributions. Test 34 observed **26.4% good weeks in 2024** and **23.12% in 2025**.

### Calibration: probability does not always equal observed frequency

Test 35 groups the 2024–2025 results by predicted probability. If probabilities were perfectly calibrated, weeks forecast at ~30% would be good roughly 30% of the time. The reproduced bins show substantial deviations:

| Predicted probability bin | Weeks | Mean prediction | Observed good weeks |
| --- | ---: | ---: | ---: |
| 0–20% | 2,010 | 12.07% | 0.30% |
| 20–40% | 1,316 | 28.92% | 6.84% |
| 40–60% | 976 | 49.34% | 50.31% |
| 60–80% | 525 | 67.47% | 83.62% |
| 80–100% | 229 | 87.47% | 100.00% |

The middle bin is close to observed frequencies, but the outer bins are **not well calibrated** in this evaluation. This matters for a product that displays probabilities to users. Test 36 repeats calibration checks on development years. No additional probability-calibration procedure (such as isotonic regression or Platt scaling) was implemented after these checks. The existing Random Forest approach was retained, and work continued on app integration. A separate updated dataset was subsequently prepared through winter 2025/26. However, this dataset update was not independently evaluated for probability calibration, and the current live app uses a different data-loading pathway.

### Relationship to the Streamlit app

Tests 8–19 and 37–39 in `ml_experiments.py` check prediction functions, invalid inputs, real resort mappings, ranking integration, app-model training and equivalence of `test_model()` with historical experimental calculations. Test 38 confirmed that the app evaluation matched the reference RF and rolling baseline for **all four development years**. The tests verify these particular integration paths; they are not a full end-to-end test of every app screen.

## 6. Prediction functions and Streamlit integration

The standalone experiments were not the endpoint: the model also had to work with the team's ski-resort data and Streamlit application.

- **Single-week prediction (Tests 8–11):** `predict_good_week()` was exercised on selected dates and supported stations. Checks included seven-day duration, ski-season boundaries and cases where a resort had no usable or trained measurement station. A historical demonstration for Davos, February 1–7, 2027, yielded **69.81%** with the tested model configuration; this is a model estimate, not a weather forecast.
- **Multiple resorts and ranking (Tests 12–14):** `predict_resorts()` produces comparable estimates for supported resorts and integrates them with the team's `rank_resorts()` logic. The experiments checked handling of unusable inputs and the ordering of results. Resort-level estimates rely on the assigned measurement stations; they are not direct measurements of every piste.
- **Matching the experiments to the application (Tests 15–19 and 38):** the app's model-training/evaluation pathways were compared against the archived Random Forest reference and rolling baseline on the historical development years. The reproduced values matched for **2020, 2021, 2022 and 2023** in the tested pathways.

These checks support **specific ML integration functions**, not a claim that every visual component, deployment setting or live data refresh was end-to-end tested. They also do not validate the displayed probabilities as perfectly calibrated.

## 7. Updating the dataset through winter 2025/26

The historical datasets were prepared in stages:

1. **`ml_dataset.csv`** — 23,046 labelled seven-day observations from 2015–2023, 19 stations. Created by `test_labels.py`, Test 73.
2. **`ml_dataset_extended.csv`** — 48,926 observations from 2000–2023, 19 stations. Created by `build_ml_dataset_extended.py` (historical interactive Tests 23–26, November 18). All 23,046 original observations were preserved; **0 conflicting labels** in the reproduced checks. This is an alternative extended-history dataset used for experimental comparisons, not a replacement for the original training dataset.
3. **`ml_test_2024_2025.csv`** — 5,056 evaluation observations from 18 stations, generated during `ml_experiments.py`, Test 32. Used to evaluate on later years without evaluating a model on its own training data.
4. **`ml_dataset_updated.csv`** — 30,218 observations, 19 stations, from 2015 through the week starting **April 24, 2026**. `build_ml_dataset_updated.py` combines the original dataset, recent evaluation labels and newly generated labels from winter 2025/26. The reproduced run found **432 overlapping station-week pairs, zero conflicting labels** and removed duplicates before saving, leaving **zero duplicate station-weeks and zero missing values**.

The updated dataset was originally prepared to provide the final app with recent, precomputed training labels through winter 2025/26. During the later integration of the shared application, a different data-loading approach was implemented: the live app retrieves historical snow-depth measurements through `data.py` and generates its training labels using `get_labels()`. This approach uses the project's existing data pipeline, while SQLite and Streamlit caching help avoid unnecessary repeated data loading and processing.

The updated CSV is therefore not used directly by the live app. It is retained in `experiments/` as an archived development dataset, documenting the data preparation and validation work. The dataset update itself does not demonstrate an improvement in predictive performance.

### Why a separate historical snow-depth CSV?

The raw `snowproof.db` is a local cache managed by `data.py`; versioning a changing database would be inconvenient and is prevented by the repository's `.gitignore`. For reproducibility, this folder instead stores **`historical_snow_depth_2000_2026.csv`**, a fixed snapshot of **192,070 daily records from 20 stations**, dated **January 1, 2000 through April 30, 2026**. It contains exactly the three relevant raw columns from SQLite: `station_code`, `date`, `snow_depth_cm`.

A CSV is human-inspectable and easy to version. The runner reconstructs the two required SQLite tables in a **temporary directory**, inserts the archived measurements and configures the temporary download log so the archived observations are not refreshed. The unusual future date in the temporary `update_table` is only a **technical offline-test marker**, *not* a genuine download date. The actual project's database and download logic are untouched.

The snapshot was intentionally limited to the period needed for dataset reconstruction. The original cache contained older measurements back to 1864; therefore **exploratory summaries of pre-2000 coverage** in `build_ml_dataset_extended.py` cannot be reproduced in their original historical form using this archive. Its generated `ml_dataset_extended.csv`, however, was reconstructed identically. This distinction matters: the archive reproduces the outputs that were checked, not every historical database statistic.

### Unfinished exploratory weather-feature comparison

In a separate, optional exploration on 29 November 2026, we considered adding historical temperature and snowfall information as additional predictors. The data download did not complete after the weather API returned `HTTP 429` (too many requests). Because a complete and consistent input dataset was unavailable, we did **not** complete a valid Random Forest-versus-weather-feature model evaluation. The exploratory local scripts were not incorporated into this reproducible archive, and no claimed improvement is based on them. This avenue was not pursued further for the submitted model.

## 8. Files and data lineage

| File | Role |
| --- | --- |
| `test_labels.py` | Original labelled-week tests and first dataset generation (Tests 1–73; some numbers used elsewhere). Writes `ml_dataset.csv` when run. |
| `ml_experiments.py` | Further modelling, baseline, time-split, 2024–2025 and integration tests (Tests 1–19, 27–39). Writes `ml_test_2024_2025.csv` when run. |
| `build_ml_dataset_extended.py` | Archived original interactive code for the longer-history training dataset (Tests 23–26). Writes `ml_dataset_extended.csv`. |
| `build_ml_dataset_updated.py` | Archived original November 19 builder for the dataset including winter 2025/26. Writes `ml_dataset_updated.csv`. |
| `ml_dataset.csv` | Archived original labelled training table, 23,046 rows. |
| `ml_dataset_extended.csv` | Archived extended-history labelled table, 48,926 rows. |
| `ml_test_2024_2025.csv` | Archived held-out evaluation labels, 5,056 rows. |
| `historical_snow_depth_2000_2026.csv` | Frozen raw snow-depth snapshot used to recreate a local SQLite database for historical runs. |
| `run_experiments.py` | Safe runner: builds an isolated working directory, recreates the database and runs four archived scripts. |
| `ml_dataset_updated.csv` | Archived updated dataset with 30,218 labelled examples from 19 stations, originally prepared for the final app and retained to document the ML development and data-validation process. |
| `../data.py`, `../streamlit_app.py`, `../resorts.csv` | Shared project dependencies. The runner copies these into its temporary working directory. |

**Data lineage:** MeteoSwiss daily snow depth → `data.py` / local SQLite cache → good-week labelling and data-quality checks → `ml_dataset.csv` → model comparison and independent evaluation; a separate extended-history branch of experimentation yields `ml_dataset_extended.csv`; evaluation data and the new 2025/26 winter are finally combined into `ml_dataset_updated.csv`.

### Development branches and preserved Git history

The machine-learning work was initially carried out in separate Git branches (`julian-machine-learning`, `julian-ml-integration` and `julian-ml-final-integration`) so that experiments and integration changes could be developed without disturbing the team's shared `skeleton-one-page` application. This separation was a development workflow choice, not a separate final product.

For the final shared repository, the historical ML experiments were copied into `experiments/` and committed as `22f6f78` (*Archive historical ML experiments and documentation*). The relevant historical branch histories were then linked into `skeleton-one-page` using Git merges with the `ours` strategy. These merges preserve the earlier commits as ancestors **without replacing the then-current project files with historical versions**. Subsequent normal merges incorporated newer team changes. The combined result was pushed to GitHub, and all three old ML branches were deleted locally and remotely after an ancestry check confirmed that their remote tips were reachable from `origin/skeleton-one-page`.

The old branch names therefore no longer need to appear in GitHub's branch list for their committed history to remain accessible through the shared branch. The individual **commits** and this archived experiment code are the historical evidence; Git does **not** automatically retain uncommitted terminal commands, output or chat discussions. A standard ZIP of the source code likewise does not include Git commit history unless Git metadata is supplied separately.


## 9. How to reproduce the experiments

### Requirements

- Download or clone the **complete `skeleton-one-page` project**, not only the `experiments/` folder.
- Use a Python environment with the dependencies listed in the project-root **`requirements.txt`**, which includes pandas, scikit-learn, Streamlit and requests. NumPy is used by the ML code and is normally installed as a dependency of the listed packages. Install with `python -m pip install -r requirements.txt`. The list exists, but a fresh independent installation of all pinned versions has **not yet been verified**; exact third-party versions can affect reproducibility.
- Ensure the project root contains `data.py`, `streamlit_app.py` and `resorts.csv`. The `experiments/` folder must contain the archived scripts, historical datasets, daily snow-depth snapshot and reproduction runner. The archived `ml_dataset_updated.csv` is not required as an input for the runner because it is regenerated in the isolated temporary working directory.

From the **project root**, execute:

```powershell
python experiments/run_experiments.py
```

The runner:

1. Checks that the files it needs are present.
2. Copies the archived scripts and shared dependencies into a **new temporary folder**.
3. In the temporary copy of `streamlit_app.py` only, protects the app's UI section with `if __name__ == "__main__":` so importing ML functions does not launch the UI. It uses a specific marker in the current source and checks syntax before running. **The project's real app is never modified.**
4. In the temporary copy of `data.py`, disables the Arosa Lenzerheide station override to restore the original resort-station mapping used during ML development. The current application and original project files remain unchanged.
5. Rebuilds temporary `snowproof.db` from `historical_snow_depth_2000_2026.csv`; marks temporary source records so no new MeteoSwiss downloads are requested by the archived tests.
6. Runs, in order, `ml_experiments.py`, `test_labels.py`, `build_ml_dataset_extended.py`, `build_ml_dataset_updated.py`.
7. Saves a separate log for each script within that temporary folder, prints its path and stops if a script exits with an error.

### Historical station-mapping compatibility

On 30 November 2026, commit `2e96850` introduced an override assigning Arosa Lenzerheide to station `ARO` instead of `ALV`. This was a correction for the current application, but the archived `test_labels.py` selects additional training stations from the resort-station mapping (Test 43). As a result, the later change excluded `ALV` when reproducing the original experiments.

To preserve the historical results without rewriting the original experiment scripts, `run_experiments.py` disables this override **only in its temporary copy of `data.py`**. The current application retains the corrected mapping. After this adjustment, all four scripts completed successfully on 4 December 2026, reproducing the expected dataset sizes of **23,046** and **48,926** examples, with zero missing original examples and zero conflicting labels in the extended-dataset checks. A new full `DataFrame.equals()` comparison was not performed during this verification.

**Important safety warning:** Do **not** run the original builder and test scripts directly from the project root to reproduce these checks. They write CSV files to the current working directory and could overwrite active project datasets. Use the runner, which isolates writes.

**Successful local verification (November 30, 2026):** All four scripts exited successfully when launched from the real `experiments/` path through the runner; the recreated `ml_dataset.csv` (23,046 rows), `ml_dataset_extended.csv` (48,926 rows) and `ml_dataset_updated.csv` (30,218 rows; at that time stored in the project root, now archived in `experiments/`) were compared with their archived originals using `pandas.DataFrame.equals()` and were **identical in column order, row order and parsed values**. The 2020–2023 reference evaluation also matched in the logs. This result was verified in the prepared local `snowproof` environment; **a clean-room run on another machine has not been verified**. `DataFrame.equals()` establishes equivalent parsed values in this environment; it does not imply byte-identical CSV files across every platform.

`missing ScriptRunContext` or cache warnings may appear because Streamlit functions are imported outside the Streamlit web runtime. They did not prevent the verified local run. A `SUCCESS` exit status alone is not proof of scientific correctness; the comparisons above are the stronger evidence.

### Scope of the automated run

All **four original scripts** execute, and the three main **derived dataset outputs** have been verified. The runner does **not** automatically compare newly created files to their originals, create a permanent report inside the repository, test all Streamlit screens or test the whole app's deployment. These are separate verification steps. Some original exploratory scripts were written to be run interactively; they are preserved here as archival code rather than rewritten into a new library.

## 10. Limitations and interpretation

1. **Snow depth is a proxy.** The 50 cm / seven-day rule is understandable and testable, but not an official definition of skiability.
2. **Station-to-resort mapping is approximate.** A measuring station may not reflect the full vertical range, piste grooming or microclimate of a resort. Unsupported or missing stations require explicit handling.
3. **Historical reliability ≠ near-term forecast.** The app estimates likelihood from past seasons and station/calendar patterns; it does not know the actual weather for a future week.
4. **Year and station variation is significant.** Baselines won in some years, seasons and stations. A single overall accuracy is insufficient.
5. **Probability calibration is imperfect.** The 2024–2025 calibration bins show that some predicted probabilities differ substantially from observed frequencies. Users should not interpret them as perfectly calibrated guarantees.
6. **Missing readings matter.** Invalid weeks and gaps should be excluded or marked unknown rather than assumed to have zero snow.
7. **Overlapping windows are correlated.** Neighbouring seven-day examples share six of seven underlying dates; the effective amount of independent information is smaller than the row count suggests.
8. **The historical snapshot has a deliberate cutoff.** It covers 2000–April 2026, not the full original database since 1864; exploratory pre-2000 database summaries differ.
9. **Reproducibility is environment-dependent.** The archived data, code and local tests establish strong reproducibility evidence, but a fresh installation should still be checked with its own dependency versions.
10. **Historical scores are not a fresh evaluation of the current app model.** The reported 2024–2025 results belong to the archived historical evaluation configuration. A separate updated dataset was subsequently prepared through April 2026, while the live app uses its own data-loading and labelling pipeline. The archived evaluation scores should therefore not be presented as an independent assessment of the currently trained app model.
11. **Not every numbered experiment survives as a separate code block.** Test 19 in `test_labels.py` was an interactive rerun; Test 20 in the follow-up sequence was an app-code change; Tests 21–22 were terminal explorations later consolidated into a script. Section 11 states where the evidence can be found and where exact original code is not independently preserved. The numerical highlights are selected findings, not claims that every possible configuration was tested.
12. **The optional temperature/snowfall extension was not completed.** A separate local exploration attempted to fetch historical weather variables for a comparison with the existing Random Forest. Retrieval was interrupted by an API rate-limit response (`HTTP 429`), leaving the input collection and subsequent model comparison incomplete. The temporary scripts (`test_temperature_experiment.py` and `test_temperature_model.py`) were not part of this archived, reproduced four-script experiment suite. No evidence was obtained that these features would improve or worsen the model. We therefore did not change the final ML approach on the basis of this unfinished exploration. It remains a possible follow-up, not a validated result.


## 11. Test-by-test navigation

The following condensed index helps reviewers locate the original work without repeating 100 separate code listings. Test numbers in the different scripts are **local to their source**; repeated numbers are not necessarily the same experiment. **Missing numbers have not been silently filled in or renumbered.** Where work was done interactively or directly in the application, we distinguish the historical discussion from code actually archived here.

### `test_labels.py` — initial development

| Tests | Focus |
| --- | --- |
| 1–4 | Good/bad/incomplete weeks and missing measurements |
| 5–9 | Real MeteoSwiss measurements, label generation, missing dates |
| 10–14 | Historical probabilities, look-ahead checks and class distribution |
| 15–18, 20–21 | Station availability, altitude, data coverage and snow levels; historical Test 19 was a temporary station-selection rerun of Test 18 (explained below) |
| 22–23 | First five-station ML dataset and split |
| 24–27 | First classifier, Brier score and historical baselines |
| 28–29 | Cyclical seasonal representation and logistic regression |
| 30–34 | First Random Forest, errors and station-specific performance |
| 35–39 | App training, resorts and measurement-station links |
| 40–47 | Laax, extra station coverage, label combination and features |
| 48–55 | Expanded dataset, new-station RF and baseline comparisons |
| 56–61 | Station identity, seasonal baseline and per-station model comparisons |
| 62–65 | Missing-data analysis and historical snow-depth features |
| 66–67 | Extra historical-depth feature, comparative results |
| 68–69 | Performance by year and predicted-vs-actual frequencies |
| 70–72 | Walk-forward RF, monthly baseline and rolling ±14-day baseline |
| 73 | Save `ml_dataset.csv` |

**What happened to Test 19?** In the **15 November 2026** development conversation, the station-selection list in the existing Test 18 was temporarily changed to `station_codes = ["ABO", "ZER", "SAF"]`, and `test_labels.py` was run again. The saved discussion reports **ABO: 3,653 measurements, zero missing, 39 good weeks; ZER: 3,653 measurements, zero missing, 282 good weeks; SAF: 3,592 measurements, 3,592 missing, no valid weeks**. The station check is historically meaningful: it helped establish why **SAF could not be used for model training**. However, the temporary modification was not kept as a standalone `# Test 19:` block in the archived original. These specific numbers come from the development conversation, **not** an independently reconstructed Test 19 in the current runner. We deliberately do not insert a newly written test into the original script and present it as historical source code.

*The historical numbering jumps from Test 18 to Test 20 in this file; it is preserved as authored.*

### `ml_experiments.py` — follow-up work

| Tests | Focus |
| --- | --- |
| 1–5 | Reproduce 19-station RF, walk-forward years and three baselines |
| 6–7 | Shared time-aware split and monthly performance |
| 8–14 | Predictions, invalid cases, resort mapping and ranking integration |
| 15–19 | App-model integration and rolling-baseline reproduction |
| 27–29 | Compare training history starting in 2000, 2010 or 2015 |
| 30–34 | Prepare and evaluate the 2024–2025 holdout data |
| 35–36 | Probability calibration in holdout and development years |
| 37–39 | Historical-average checks and app-to-experiment agreement |

**What happened to Tests 20–26?** The numbering reflects different places where work was carried out on **18 November 2026**:

| Historical test | What happened | Where a reviewer can inspect the work today |
| --- | --- | --- |
| **20** | The model-evaluation logic, including walk-forward evaluation and the rolling historical baseline, was integrated into the app's `test_model()` function rather than appended to `ml_experiments.py`. | `../streamlit_app.py`, especially `test_model()`, and the agreement checks in `ml_experiments.py`, Tests 15–19 and 38. The exact **historical** version should be identified using Git history before claiming the current function is byte-for-byte the original Test 20. |
| **21** | Interactive historical data-availability exploration across time periods. | The first exploratory block of `build_ml_dataset_extended.py` (`winter`, `period`, grouped availability). The test number is **not** written as a comment in the archived script. |
| **22** | Interactive examination of older measurements and per-station completeness. | The next exploratory block of `build_ml_dataset_extended.py` (`older`, `station_quality`). Again, this is **not** separately labelled `# Test 22:` in that file. |
| **23** | Count valid seven-day ski weeks in the extended historical period. | Explicit `# Test 23:` section of `build_ml_dataset_extended.py`. |
| **24** | Check seven-day windows crossing the end of 2023. | Explicit `# Test 24:` section of `build_ml_dataset_extended.py`. |
| **25** | Build and check expanded labels against the original dataset. | Explicit `# Test 25:` section of `build_ml_dataset_extended.py`. |
| **26** | Save the expanded historical dataset. | Explicit `# Test 26:` section of `build_ml_dataset_extended.py`; produces `ml_dataset_extended.csv`. |

**Evidence boundary:** The script preserves the computational approach used for Tests 21–26, but it is an archived consolidation of **interactive terminal code**, not seven separately saved test files. Its initial exploration included an original database cache with pre-2000 measurements; the frozen CSV provided here starts in 2000, so those older coverage summaries are **not exactly reproducible** with the runner. The subsequent derived dataset **was** recreated and matched against the original. The Test 20 historical application change is not separately saved in this archive; a link to its exact Git commit would provide stronger provenance and remains a final Git-history check.

*The jump from Test 19 to Test 27 is intentional and preserved, rather than silently renumbered.*

### Historical dataset builders

- `build_ml_dataset_extended.py`: inspect historical snow-depth coverage (including some pre-2000 exploratory summaries when an older, full SQLite cache is available), calculate valid weekly windows, compare original labels, and write `ml_dataset_extended.csv` (48,926 examples).
- `build_ml_dataset_updated.py`: read existing labels, create winter 2025/26 labels from the archived daily measurements, verify 432 overlaps without conflicting labels, remove duplicate station-weeks and write `ml_dataset_updated.csv` (30,218 examples).

---

**Evidence basis:** Archived original Python scripts (`test_labels.py`, `ml_experiments.py`, the two `build_*.py` files) and their successful reproduction logs dated November 30, 2026. The reconstruction of the **missing test numbering** also relies on the original development conversations from 15 and 18 November 2026; such conversation-based details are explicitly identified in Section 11 and should not be mistaken for newly rerun source-code tests. The caveats identify where comparison and reproduction scope are narrower than general claims about model quality.
