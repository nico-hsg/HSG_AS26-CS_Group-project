# Contributions

Fill this in during the project, not at the end. One row per piece of work. Link the pull request if there is one.

| Date | Person | Task | What I did | Files | Pull request |
|---|---|---|---|---|---|
| 22.10. to 24.10.2026 | Fabio | 1, 2 | Planned the project structure: defined what the app and the skeleton must contain, decided the setup (one file, no database, task split, placeholder format), reviewed every version, set up the GitHub repository and the Streamlit deployment. From this plan, Claude Code wrote the empty template (section headings, function names, docstrings and TODO placeholders, no app logic) and the document templates (see GENAI_LOG.md). | all | |
| 25.10.2026 | Nico | 3 | Wrote `load_stations`: the MeteoSwiss stations that measure snow depth (station list filtered with the data inventory) | `data.py` | commit dda4304 |
| 25.10.2026 | Nico | 3 | Wrote `load_snow_depth`: daily snow depth per station, combining the historical and recent MeteoSwiss files | `data.py` | commit 0ce8b30 |
| 26.10.2026 | Nico | 3, 4 | Designed and built the SQLite database (`snow_depth_table`, `update_table`) with save and read functions and a download logbook, so snow data is only downloaded when needed | `data.py`, `.gitignore` | commits c81a556, 10caae9, 8cc2257 |
| 26.10.2026 | Nico | 3 | Moved Section 1 into its own file, `data.py` (agreed with the team), and updated the README | `data.py`, `streamlit_app.py`, `README.md` | commit c2a2903 |
| 26.10.2026 | Nico | 5 | Chose the 20 resorts and the approach (hand-made list first), and wrote `load_resorts`. The data in `resorts.csv` was collected with Claude Code, with a source for every row and summit heights from the swisstopo height API | `resorts.csv`, `data.py` | commit 8b02c27 |
| 26.10.2026 | Nico | 4 | Defined the rule for linking a snow station to each resort (≤ 15 km away, ≤ 200 m below the resort's base, the nearest one wins) and wrote `measure_distance_km` and `link_stations_to_resorts` | `data.py` | commit 255618b |
| 26.10.2026 | Nico | 3 | Added `load_weather` (Open-Meteo archive). The code was written by Claude Code because of the time budget; I reviewed and tested it | `data.py` | commit 7588420 |
| 26.10.2026 | Nico | 5 | Planned a possible Version 2 (piste km and lifts from OpenStreetMap) and decided to keep the official figures for this version; the OpenStreetMap test was run by Claude Code | `data.py` | commit 28cbe89 |
| 28.11.2026 | Nico | 4 | Aligned all descriptions with the team's average good-week rule; added docstrings to `check_good_week` and `label_good_weeks`, and made them use the Section 0 settings | `streamlit_app.py`, `README.md` | commit 65b0c5a |
| | | | | | |

## Summary per person

| Person | Tasks | Where | Short description of the contribution |
|---|---|---|---|
| Fabio | 1, 2, 12, 13, part of 10 | `streamlit_app.py` sections 0 and 6, the two "About" tabs in section 5 | |
| Nico | 3, 4, 5 | `data.py` (Section 1), `resorts.csv`, Section 2 of `streamlit_app.py` (with Julian) | The data layer: MeteoSwiss stations and snow depth with a SQLite cache, Open-Meteo weather, the resort list, and the link between each resort and its snow station; the good-week rule's documentation with Julian |
| Julian | 6, 7 | `streamlit_app.py` sections 2 and 3 | |
| Jan | 8, 9 | `streamlit_app.py` section 4 | |
| Noah | 10, 11 | `streamlit_app.py` section 5 | |
| Everyone | video, documentation, GenAI reflection | `README.md`, `CONTRIBUTIONS.md`, `GENAI_LOG.md` | |
