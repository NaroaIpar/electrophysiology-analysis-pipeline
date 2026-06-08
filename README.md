# Electrophysiology Analysis Pipeline

**Author:** Naroa Iparraguirre Villar
**Institution:** University of the Basque Country (UPV/EHU) & Achucarro Basque Center for Neuroscience

## Overview

A Python pipeline that automates the full analysis of whole-cell patch-clamp recordings (`.abf` files) from two experimental groups: **Control** and **Pathological** (Kainic Acid model). The pipeline covers feature extraction from raw traces, exploratory data analysis, unsupervised clustering, and supervised classification — all driven by Jupyter Notebooks.

---

## Prerequisites

- Python 3.10 or higher
- Jupyter Notebook

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Data Structure

Place your raw `.abf` recordings inside `Data/Raw/` following this exact hierarchy. The pipeline discovers cells automatically by folder name.

```
Data/
└── Raw/
    ├── Control/
    │   ├── DDMMYY-cell1/
    │   │   ├── xxxxxxx.abf
    │   │   ├── xxxxxxx.abf
    │   │   └── ...
    │   └── DDMMYY-cell2/
    │       └── ...
    └── Pathological/
        ├── DDMMYY-cell1/
        │   └── ...
        └── DDMMYY-cell2/
            └── ...
```

**Rules:**
- Each cell gets its own folder (e.g., `260424-cell1`).
- All `.abf` files for that cell go directly inside its folder.
- The group label (`Control` / `Pathological`) is inferred from the parent folder name — spelling must match exactly.
- Never modify files inside `Data/Raw/`.

---

## Protocol Requirements

The pipeline parses `.abf` files by the protocol name embedded in each file. For a recording to be processed, its protocol must match one of the following strings exactly:

| Protocol name | Feature extracted |
|---|---|
| `VmREC` | Resting membrane potential (RMP) |
| `BasalCurrentDepStep` | Input resistance (Rin), capacitance (Cm), EPSC/IPSC |
| `k-currents` | Potassium currents (Ik), Ih hyperpolarization-activated currents |
| `k-currents OUTWARD` | Sodium currents (INa) |
| `APrheobase` | Action potential metrics (rheobase, threshold, amplitude, AHP, half-width) |
| `IORelationship` | Firing rate per current step |

Files with unknown protocols are skipped with a warning.

---

## Configuration

Open [config.py](config.py) to tune pipeline-wide parameters before running any notebook.

The key sections are:

- **`DIRECTORIES`** — input/output folder paths (defaults work out of the box).
- **`TARGET_PROTOCOLS`** — list of protocol names the pipeline will process.
- **`IMPUTE_PARAMS`** — missing-value strategy and feature engineering options.
- **`CLUST_SETTINGS`** — UMAP, t-SNE, and outlier detection parameters.
- **`ML_SETTINGS`** — random seed, cross-validation folds, FDR alpha.
- **`PARAM_GRIDS`** — hyperparameter search spaces for each classifier.

---

## Running the Pipeline

Run the notebooks **in order**. Each notebook saves its outputs to `Data/Databases/` so the next one can load them.

### Step 1 — Feature Extraction

**[`notebooks/00_create_datasets.ipynb`](notebooks/00_create_datasets.ipynb)**

Iterates over every cell folder in `Data/Raw/`, reads each `.abf` file, extracts biophysical features per protocol, and writes the raw feature table to `Data/Databases/raw/dataset_raw.csv`.

This is the most time-consuming step. Set `plot_it=True` to visualise traces and cursor placement as the pipeline runs, or `save_plot=True` to write PNG diagnostic figures to `outputs/figures/raw/`.

> Optional companion notebook: [`notebooks/01_raw_dataset_creation_trace.ipynb`](notebooks/01_raw_dataset_creation_trace.ipynb) — processes a single cell step-by-step so you can inspect cursor placement and intermediate signals.

### Step 2 — Exploratory Data Analysis

**[`notebooks/02_exploratory_data_analysis.ipynb`](notebooks/02_exploratory_data_analysis.ipynb)**

Loads the raw dataset, applies group-median imputation, and generates:
- Per-feature distribution plots and boxplots split by phenotype
- Correlation heatmaps (tabular features and sweep time-series)
- Mutual information rankings
- FDR-corrected Mann-Whitney statistical table

Processed datasets for EDA are saved to `Data/Databases/eda/`.

### Step 3 — Unsupervised Clustering

**[`notebooks/03_clustering_analysis.ipynb`](notebooks/03_clustering_analysis.ipynb)**

Scales features and runs dimensionality reduction and clustering:
- **PCA**, **t-SNE**, **UMAP** — 2D and 3D embeddings
- **K-Means** — silhouette-optimised cluster count
- **HDBSCAN** — density-based clustering with parameter sweep

All embedding and cluster plots are saved to `outputs/figures/clustering/`.

### Step 4 — Predictive Modelling

**[`notebooks/04_predictive_modelling_experimentation.ipynb`](notebooks/04_predictive_modelling_experimentation.ipynb)**

Runs nested cross-validation with GridSearchCV over multiple classifiers:
- Standard: Decision Tree, Random Forest, SVM, XGBoost
- HDLSS-specific: BC-SVM, DBDA, GQDA (suitable for high-dimensional, low-sample-size settings)

Experiment runs, metrics, and model artefacts are logged to MLflow under the `tracking/` directory. Launch the MLflow UI with:

```bash
mlflow ui --backend-store-uri tracking/mlruns
```

---

## Outputs

```
outputs/
├── figures/
│   ├── raw/          ← raw trace PNGs, one subfolder per cell
│   ├── eda/          ← distribution and correlation plots
│   ├── stats/        ← cluster profile boxplots
│   └── clustering/   ← UMAP/PCA/t-SNE/K-Means/HDBSCAN plots
└── modelling/        ← model evaluation artefacts

Data/Databases/
├── raw/              ← dataset_raw.csv  (one row per cell, one column per raw feature)
├── eda/              ← imputed datasets for EDA and statistics
└── ml/               ← scaled/engineered datasets for ML

tracking/             ← MLflow experiment database and run artefacts
```

---

## Project Structure

```
TFM_patology_mouse/
├── Data/
│   ├── Raw/                    ← your ABF recordings (see Data Structure above)
│   └── Databases/              ← auto-generated CSVs (do not edit manually)
├── notebooks/
│   ├── 00_create_datasets.ipynb
│   ├── 01_raw_dataset_creation_trace.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_clustering_analysis.ipynb
│   └── 04_predictive_modelling_experimentation.ipynb
├── src/
│   ├── extract_features.py     ← ABF parsing and biophysical feature extraction
│   ├── clean_and_impute.py     ← missing-value handling and feature engineering
│   ├── unsupervised_learning.py
│   ├── baseline_predictive_modellilng.py
│   ├── data_io.py              ← I/O helpers (load/save CSV, save figures)
│   ├── hdlss_models.py               ← HDLSS classifier implementations
│   ├── ttest.py
│   └── experiments.py
├── outputs/                    ← auto-generated figures
├── tracking/                   ← MLflow runs
├── config.py                   ← pipeline configuration
└── requirements.txt
```
