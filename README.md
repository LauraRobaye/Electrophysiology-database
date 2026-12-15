# Electrophysiology Database

An interactive Streamlit dashboard designed to analyze and compare neuronal electrophysiological properties of neurones from acute and organotypic culture slices across brain regions, supporting data-driven neuroscientific research, promote *in silico* modeling and the 3Rs ethical framework (Reduction and Refinement).

Open the Streamlit app: https://electrophysiology-database.streamlit.app

---

## Key Features

* **Interactive Database Explorer:** Filter recordings by brain region and source, inspect metadata and electrophysiological features, and export filtered subsets as CSV.
* **Interactive PCA Explorer:** Project multidimensional electrophysiological features into a reduced 2D space (`PC1` / `PC2`) with customizable coloring and marker symbols to explore phenotypic clusters.
* **Phenotypic Classification & Literature Z-Scores:** Train a Random Forest classifier dynamically on labeled single-cell records with class confidence estimates and feature importances, and compare profiles against literature `group_summary` entries using z-scores (`±2 SD` thresholds).
* **In Silico Calibration & Modeling:** Extract median and dispersion parameters from filtered recordings to generate simulation snippets (Leaky Integrate-and-Fire / Hodgkin-Huxley) and JSON profiles, with a live Euler preview.
* **Collaborative Database Modification (`05 // DATABASE MODIFICATION`):** Add new `single_cell` or `group_summary` records (with explicit **Not reported** / `NULL` handling and automatic `SD` conversion from `SEM` when `n_cells` is provided), edit all existing neuron fields with pre-filled values, or delete records under access-code protection.
* **Cloud & Local Fallback Storage:** Connects to PostgreSQL (Supabase) with automatic fallback to local SQLite databases.

---

## Tech Stack

* **Language:** Python 3.9+
* **App & UI:** Streamlit, Plotly
* **Data & modeling:** Pandas, SQLite, Scikit-Learn
* **Database:** PostgreSQL (`psycopg`/ Supabase), SQLite
* **Version control:** Git & GitHub

---

## Project Structure

```text
drn-electrophys-comparator/
├── data/
│   ├── public_electrophys.db      # Public fallback SQLite database
│   └── electrophys_database.db    # Local SQLite database
├── scripts/
│   └── import_literature_csv.py   # Batch CSV import helper
├── src/
│   ├── ml_pipeline.py             # Feature definitions, Random Forest & z-score helpers
│   └── update_neuron.py           # Record insertion, dispersion conversion & updates
├── identity.py                    # Cell identity harmonization helpers
├── app.py                         # Streamlit application
├── requirements.txt               # Project dependencies
├── .gitignore                     # Security rules (ignores secrets and local private files)
└── README.md