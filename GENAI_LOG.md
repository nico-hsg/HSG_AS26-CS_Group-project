# GenAI log

We log every use of generative AI here: what we asked, what we used, and what we changed ourselves.
This is part of our grade (requirement 7) and of the video.

## Starting point

We planned the app, its sections and the task split ourselves. From this plan, Claude Code wrote the empty template of
`streamlit_app.py` (section headings, function names, docstrings and TODO placeholders, without any app logic) and the
documentation templates. The logic behind the TODOs is written by each of us; where AI helped with it, the row below and
the declaration in the code say so.

## Log

| Date | Person | Tool | What we asked | What we used | What we changed ourselves |
|---|---|---|---|---|---|
| 22.10. to 24.10.2026 | Team | Claude Code | Project structure as one file with placeholders only | one-file skeleton (branch `skeleton-one-page`), docs templates | |
| 25.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain the MeteoSwiss data and the pandas tools for load_stations, and review my code | Explanations and review only | Wrote all of load_stations myself |
| 25.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain the MeteoSwiss daily files and the pandas tools for load_snow_depth, and review my code | Explanations and review only | Wrote all of load_snow_depth myself |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain how to set up the SQLite database and .gitignore, and review my code | Explanations and review only | Wrote init_database myself |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain how to save and read pandas tables with SQLite, and review my code | Explanations and review only | Wrote save_snow_depth and read_snow_depth myself |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain the download logbook (update_table) and give fill-in templates for mark_downloaded, needs_download and load_snow_depth; review my code | Explanations, templates with blanks, review | Filled in the logic and wrote download_snow_file myself |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Collect the data for `resorts.csv` (20 resorts): coordinates from the swisstopo search API, summit heights from the swisstopo height API where the top lift reaches a named peak (7 resorts), other piste km, lifts and altitudes from web searches | The whole `resorts.csv`, as a first version until we compute piste km and lifts from OpenStreetMap; each row cites its sources | Chose the approach (hand-made list first, OpenStreetMap later) and which resorts to include |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Explain how to match stations to resorts (rule options, distance formula, a column-based approach segment by segment); review my code | Explanations and review | Chose the rule, wrote measure_distance_km and link_stations_to_resorts myself |
| 26.10.2026 | Nico | Claude Code (Claude Opus 5.5) | Write load_weather (Open-Meteo Historical Weather API) because of a time budget | The whole function and the WEATHER_URL constant, cited in the source code | Reviewed and tested it |
| 30.10.2026 and 17.11.2026 | Jan | ChatGPT / Codex (OpenAI), model Astra 6.1 | filter_resorts(), rank_resorts() | The assistant answered questions, reviewed changes and also suggested implementations, including the travel-filter loop and the ranking steps. | I worked through the filtering and ranking logic and wrote or adapted parts of the code. |
| 04.11.2026–17.11.2026 | Jan | ChatGPT / Codex (OpenAI), model Astra 6.1 | travel_time_minutes() | The assistant reviewed the code and suggested corrections and simplifications. | Developed and adapted by myself with assistance. |
| 16.10.2026 | Noah | ChatGPT (OpenAI), model GPT-6 | I asked ChatGPT to recommend suitable Streamlit functions for each of the filters. | I used the recommendations to identify the appropriate Streamlit functions. | I implemented the filters myself using the recommended functions. Afterwards, I asked ChatGPT to review my code and suggest any necessary additions or improvements. |
| 18.11.2026 | Jan | ChatGPT / Codex (OpenAI), model Astra 6.1 | check_starting_place() | The assistant helped with the first version, explained the location-search API and helped with input handling and error messages. | Defined the desired behaviour for invalid locations and location suggestions, worked through the code and adapted it to the project. |
| 27.11.2026 | Jan | ChatGPT / Codex (OpenAI), model Astra 6.1 | Testing | The assistant ran isolated tests with controlled examples and live checks of the transport API. | |
| 27.11.2026 | Fabio | Claude Code | Explain what test_model() returns and draft the two About tabs | First draft of show_about_model(), show_about_us() and the navigation | Reviewed the draft line by line, decided what stays (chart and Brier score as proof for Req 5), integrated it and fixed the errors myself |
| 27.11.2026 | Fabio | Claude Code | Run Julian's test_model() once to get the real results | The results table, saved as model_results.csv | Checked where the numbers come from, decided to commit them and asked Julian to confirm them |
| 27.11.2026 | Fabio | Claude Code | Write a script that automatically saves the test results to model_results.csv | The whole script (model_results_maker.py) | Reviewed and tested it |
| 28.11.2026 | Nico | Claude Code (Claude Opus 5.5) | Find every place that still described the old good-week rule, and align it with the team decision (average snow depth) | Docstrings for check_good_week and label_good_weeks, Section 0 settings used instead of fixed numbers, updated wording in the file header and README | Checked that the labels stay identical (tested on Davos and Zermatt 2018-2021) and reviewed the diff |
| 28.11.2026 | Nico | Claude Code (Claude Opus 5.5) | Check how the team cites AI in the code, and write the AI usage declaration for my part (following the teacher's feedback: name the model, point to this log) | The declaration block in data.py, the note in Section 2 and the model name in my rows of this log | Checked every statement in the declaration against what really happened |
| 28.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Make the AI declarations in the code consistent (Nico's and Jan's), and write the declarations for my own parts | The common declaration format, the blocks for `model_results_maker.py` and the About tabs, the reformatted blocks of Nico and Jan (content unchanged) | Decided to remove the reference lines, got the model name from Jan, and checked every block against our log |
| 28.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Small fixes from the review: improve the wording of my Home text, the canton list from `resorts.csv`, a cache for the travel times | Improved wording of my Home text, the new canton list, the cache line | Wrote the content of the Home text myself, chose which fixes to do now, tested them in the app, and told Noah and Jan |
| 28.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Remove admin text from finished code, and rewrite the README for the graders | The cleaned-up comments and the new README | Decided which TODOs stay until the others are finished, and checked the README against the app |
| 28.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Find out why the Holidayplanner crashed on my computer, and fix the download | `read_meteoswiss_csv()` in `data.py` (already cited in the code) | Tested the fix |
| 29.10.2026 | Noah | ChatGPT (OpenAI), model GPT-6 | I asked ChatGPT how to make the optional nature of the filters, especially the public travel time filter, more obvious. I also asked how to use the help parameter and how to combine the separate start date and end date inputs into a single date range input. | I used the suggestion for making the optional nature of the filter clearer. I also used the explanations about the help parameter and the combined date range input as guidance. | I implemented the optional filter display and the help texts myself. I used the AI-generated suggestion for the combined date range input, implemented it, and checked that it worked correctly. |
| 30.11.2026 | Nico | Claude Code (Claude Opus 5.5) | Fill the missing piste km by colour (blue, red, black) in `resorts.csv` for the 15 resorts without them | The colour figures from Snowtrex and skiresort.info, a source added to each row, and the note in the load_resorts docstring | Spotted the gaps, checked the numbers against the official totals and reviewed the diff |
| 30.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Find out why every click on the Holidayplanner takes about 40 seconds, and fix it | The diagnosis (the good-week labels were calculated again on every click) and `get_labels()`, a cached helper around `label_good_weeks()` (cited in the code) | Chose the cache over the other options (labels from the CSV, rewriting `label_good_weeks()`), and tested that the labels stay identical and the second click is instant |
| 30.11.2026 | Nico | Claude Code (Claude Opus 5.5) | Make the km per colour add up to the official total for the 8 resorts where they did not | The scaling (each source's colour shares applied to the official total, rounded so the sum is exact) and the updated notes in `resorts.csv` and the load_resorts docstring | Decided that the colours must add up to the total, and checked the result |
| 30.11.2026 | Fabio | Claude Code (Claude Opus 5.5) | Find out why Arosa Lenzerheide only shows about 10% in December | The diagnosis (the resort was linked to station Alvaneu in the Albula valley instead of Arosa) and a small fix: the `STATION_OVERRIDES` exception in `data.py` (a few lines; the linking rule itself is unchanged) | Spotted the wrong value in the app, checked that a stricter altitude limit would break other resorts, chose the exception, and tested that only Arosa changes |
| | | | | | |

## Reflection (for the video)

- What did GenAI help us with?
- Where was it wrong or not helpful?
- What did we learn by writing the logic ourselves?
