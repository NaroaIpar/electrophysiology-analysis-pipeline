# config.py

"""
=========================================================
ELECTROPHYSIOLOGY PIPELINE CONFIGURATION
=========================================================
Modify the values below to tune the pipeline parameters.
"""

# --- DIRECTORIES ---
DIRECTORIES = {
    # Input
    "raw_data":           "Data/Raw",

    # Processed databases by pipeline stage
    "databases_raw":      "Data/Databases/raw",
    "databases_eda":      "Data/Databases/eda",
    "databases_ml":       "Data/Databases/ml",

    # Output figures by pipeline stage
    "outputs_raw":        "outputs/figures/raw",
    "outputs_eda":        "outputs/figures/eda",
    "outputs_stats":      "outputs/figures/stats",
    "outputs_clustering": "outputs/figures/clustering",
    "outputs_modelling":  "outputs/modelling",

    # MLflow tracking (mlflow.db + mlruns/)
    "tracking":           "tracking",
}

DATABASES_NAMES = {
    "raw_dataset_name": "dataset_raw.csv",
    "dataset_for_eda_stats_name": "dataset_eda_stats.csv",
    "dataset_for_eda_sweeps_name": "dataset_eda_sweeps.csv",
    "dataset_for_ml_stats_name": "dataset_ml_stats.csv",
    "dataset_for_ml_max_common_name": "dataset_ml_sweeps_max_common.csv",
    "dataset_for_ml_median_neutral_name": "dataset_ml_sweeps_imputed_median_sweeps.csv",
    "dataset_for_ml_almost_max_neutral_name": "dataset_ml_sweeps_imputed_max_sweeps.csv",
    "dataset_for_ml_median_col_median_name": "dataset_ml_sweeps_imputed_median_sweeps.csv",
    "dataset_for_ml_almost_max_col_median_name": "dataset_ml_sweeps_imputed_max_sweeps.csv"
}

# --- PIPELINE THRESHOLDS & PARAMETERS ---
IMPUTE_PARAMS = {
    # Drop features if they are less than this % full (e.g., 0.75 = 75%)
    "column_fill_threshold": 0.75,
    
    # Treat absent Action Potentials in FR protocols as 0 Hz
    "fill_fr_with_zeros": True,
    
    # Mathematical features to engineer from time-series sweeps
    "engineered_stats": ['mean', 'median', 'min', 'max', 'std', 'slope', 'q1', 'q3', 'moving_avg']
}

# --- TARGET PROTOCOLS ---
# Only extract data from .abf files matching these names
TARGET_PROTOCOLS = [
    "VmREC",
    "BasalCurrentDepStep",
    "k-currents",
    "k-currents OUTWARD",
    "APrheobase",
    "IORelationship"
]

VOLTAGE_CHANNEL = 0
CURRENT_CHANNEL = 0


# --- CLUSTERING & DIMENSION REDUCTION SETTINGS ---
CLUST_SETTINGS = {
    "outlier_contamination_rate": 0.05,  # 5% of data flagged as outliers by Isolation Forest
    
    # t-SNE specific parameters
    "tsne_perplexity": 10,               # Lower value optimized for small datasets (e.g., N=45 cells)
    
    # UMAP specific parameters
    "umap_n_neighbors": 5,               # Balances local vs global structure
    "umap_min_dist": 0.1                 # Controls how tightly UMAP packs points together
}


# --- ML & STATISTICAL SETTINGS ---
ML_SETTINGS = {
    "random_state": 42,
    "kmeans_n_init": 10,       # Number of time the k-means algorithm will be run with different centroid seeds
    "max_k_clusters": 5,       # Maximum number of clusters to test in Silhouette analysis
    "fdr_alpha": 0.05,         # Threshold for statistical significance
    "n_jobs": -1,              # Parallelism: -1 uses all available cores
}

# --- VISUAL IDENTITY ---
COLORS = {
    "Control": "forestgreen",
    "Pathological": "crimson",
    "Noise": "lightgray",
    "Normal_Marker": "o",
    "Outlier_Marker": "X"
}

# --- EXPERIMENTATION & VALIDATION SETTINGS ---
EXPERIMENT_SETTINGS = {
    # CV Folds: Adjust based on the size of the murine dataset to ensure adequate class representation
    "cv_outer_splits": 5,
    "cv_inner_splits": 5,
    "bootstrap_iterations": 100,

    # Feature Selection parameters
    "feature_selection_k_values": [3, 5, 7, 10, 15],
    "rfecv_step_options": [1, 2, 5],
    "corr_methods": ["pearson", "spearman"],

    # Standard scoring metrics for evaluating electrophysiological classification
    "scoring_metrics": {"Accuracy": "accuracy", "F1": "f1_macro"},

    # Key from scoring_metrics that GridSearchCV uses to select the best model
    "refit_metric": "F1",

    # Whether to include HDLSS-specific classifiers (BC-SVM, DBDA, GQDA)
    "include_hdlss": True,
}

# --- FEATURE SELECTION ESTIMATOR SETTINGS ---
# Fixed hyperparameters for the estimators used inside RFECV / MI / Correlation selection.
# Kept conservative to avoid overfitting on this small electrophysiology dataset.
FEATURE_SELECTION_ESTIMATORS = {
    "RandomForest": {
        "n_estimators": 100,
        "max_depth": 5,
        "class_weight": "balanced",
    },
    "XGBoost": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.01,
        "eval_metric": "auc",
    },
}

# --- HYPERPARAMETER GRIDS ---
# Dictionary defining the search space for supervised classifiers.
# Ranges are kept constrained to prevent overfitting on the limited cell count.
PARAM_GRIDS = {
    "Decision Tree": {
        "classifier__max_depth": [2, 3, 5],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 3, 5],
        "classifier__class_weight": ["balanced", None],
    },
    "Random Forest": {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [2, 3, 5],
        "classifier__min_samples_leaf": [1, 3],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    },
    "SVM": {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__kernel": ["linear", "rbf"],
        "classifier__gamma": ["scale", "auto"],
        "classifier__class_weight": ["balanced", None],
    },
    "XGBoost": {
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.01, 0.1, 0.2],
        "classifier__max_depth": [3, 5],
        "classifier__subsample": [0.6, 0.8, 1.0],
        "classifier__colsample_bytree": [0.6, 0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__gamma": [0, 0.1, 0.5],
    },
    # HDLSS classifiers: BC-SVM uses a list of grids (one per kernel family);
    # DBDA and GQDA have no tuneable hyperparameters.
    "BC-SVM": [
        {
            "classifier__C":      [1e10, 1e12],
            "classifier__kernel": ["rbf"],
            "classifier__gamma":  ["scale", "gamma_0"],
        },
        {
            "classifier__C":      [1e10, 1e12],
            "classifier__kernel": ["laplacian", "poly"],
            "classifier__gamma":  ["scale", "auto"],
        },
    ],
    "DBDA": {},
    "GQDA": {},
}
