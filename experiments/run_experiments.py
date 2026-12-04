
# =============================================================================
# SNOW-PROOF - EXPERIMENT REPRODUCTION RUNNER
# AI USAGE DECLARATION (Julian)
# =============================================================================
# Tool and model: ChatGPT (OpenAI), model GPT-6.
# Full AI usage details: see ../GENAI_LOG.md.
#
# This script was developed with ChatGPT to reproduce the archived
# Snow-Proof ML experiments safely and consistently.
#
# ChatGPT generated the Python implementation and helped with
# troubleshooting and verification through follow-up conversations.
# Julian executed the suggested commands locally in VS Code,
# reported outputs and errors, asked questions and reviewed
# the results with ChatGPT.
#
# The runner copies the required files into a temporary directory,
# prepares a temporary Streamlit app copy for safe imports,
# rebuilds a local SQLite database from archived snow measurements,
# and executes the four historical experiment scripts.
#
# The original project files are not modified by this runner.
# The archived experiment scripts are executed without changing
# their Python source code.
#
# The historical snow measurements originate from MeteoSwiss,
# not from AI.
#
# On 30 November 2026, the four archived scripts completed
# successfully in the prepared local environment.
# Additional manual comparisons using pandas.DataFrame.equals()
# confirmed that the three main reconstructed datasets matched
# the archived versions in column order, row order and values.
# These comparisons are not implemented in this runner itself.
#
# This verification does not establish full application testing,
# independent installation reproducibility or scientific validity
# of all model predictions.
#
# See README.md for the reproduction procedure, results
# and limitations.
# =============================================================================


from pathlib import Path
import ast
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import pandas as pd


# When testing, the project folder can be supplied as an argument.
# When installed in experiments/, the parent is the project folder.
script_folder = Path(__file__).resolve().parent

if len(sys.argv) > 1:
    project = Path(sys.argv[1]).resolve()
else:
    project = script_folder.parent

experiments = project / "experiments"

experiment_files = [
    "ml_experiments.py",
    "test_labels.py",
    "ml_dataset.csv",
    "ml_dataset_extended.csv",
    "ml_test_2024_2025.csv",
    "build_ml_dataset_extended.py",
    "build_ml_dataset_updated.py",
    "historical_snow_depth_2000_2026.csv",
]

project_files = [
    "streamlit_app.py",
    "data.py",
    "resorts.csv",
]

# Check all files before starting
required = (
    [experiments / name for name in experiment_files]
    + [project / name for name in project_files]
)

missing = [str(path) for path in required if not path.is_file()]

if missing:
    raise FileNotFoundError(
        "Missing required files:\n" + "\n".join(missing)
    )

# Create a completely separate working folder
work = Path(tempfile.mkdtemp(prefix="snowproof_experiments_"))

for path in required:
    shutil.copy2(path, work / path.name)

print("Temporary working folder:", work)
print("Files copied:", len(required))

# Restore the original resort-station mapping for historical experiments.
# Commit 2e96850 (30 November 2026) introduced an Arosa Lenzerheide
# override, which changed the station selection in Test 43.
# This adjustment affects only the temporary data.py copy.
data_path = work / "data.py"
data_code = data_path.read_text(encoding="utf-8")

original_override = 'STATION_OVERRIDES = {"Arosa Lenzerheide": "ARO"}'
historical_override = "STATION_OVERRIDES = {}"

if data_code.count(original_override) != 1:
    raise RuntimeError(
        "Expected Arosa Lenzerheide override not found exactly once."
    )

data_code = data_code.replace(
    original_override,
    historical_override,
    1
)

ast.parse(data_code)
data_path.write_text(data_code, encoding="utf-8")

print("Historical station mapping restored in temporary data.py.")


# Prepare the temporary Streamlit app for importing
app_path = work / "streamlit_app.py"
app = app_path.read_text(encoding="utf-8")

marker = "# The following section codes the overall user interface."

if app.count(marker) != 1:
    raise RuntimeError("Streamlit UI marker not found exactly once.")

before, after = app.split(marker, 1)
ui = marker + after

# Put only the UI section behind the main guard
guarded_ui = "".join(
    "    " + line if line.strip() else line
    for line in ui.splitlines(keepends=True)
)

modified_app = before + 'if __name__ == "__main__":\n' + guarded_ui

# Check Python syntax before using the copy
ast.parse(modified_app)
app_path.write_text(modified_app, encoding="utf-8")

print("Temporary Streamlit copy prepared.")


# Rebuild SQLite from the archived historical measurements
snow = pd.read_csv(
    work / "historical_snow_depth_2000_2026.csv"
)

with sqlite3.connect(work / "snowproof.db") as conn:
    conn.execute("""
        CREATE TABLE snow_depth_table (
            station_code TEXT,
            date TEXT,
            snow_depth_cm REAL,
            PRIMARY KEY (station_code, date)
        )
    """)

    conn.execute("""
        CREATE TABLE update_table (
            dataset TEXT,
            location TEXT,
            download_date TEXT,
            PRIMARY KEY (dataset, location)
        )
    """)

    conn.executemany(
        "INSERT INTO snow_depth_table VALUES (?, ?, ?)",
        snow.itertuples(index=False, name=None)
    )

    # Prevent automatic downloads during archived experiments
    for station in snow["station_code"].unique():
        for dataset in ["snow_historical", "snow_recent"]:
            conn.execute(
                "INSERT INTO update_table VALUES (?, ?, ?)",
                (dataset, station, "9999-12-31 00:00")
            )

print("Historical database rebuilt:", len(snow), "measurements")


# Execute the unchanged historical experiments
for script in [
    "ml_experiments.py",
    "test_labels.py",
    "build_ml_dataset_extended.py",
    "build_ml_dataset_updated.py",
]:
    print("\nRunning:", script)

    log_path = work / f"{Path(script).stem}_testlauf.log"

    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, "-u", script],
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    if result.returncode != 0:
        print("ERROR:", script)
        print("See log:", log_path)
        sys.exit(result.returncode)

    print("SUCCESS:", script)
    print("Log:", log_path)

print("\nAll historical experiment scripts finished successfully!")
