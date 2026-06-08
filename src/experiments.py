"""
NeuroThesis Pipeline - Experimentation utilities for predictive modelling.

Provides functions for:
  - Loading the standard feature sets (stats, sweeps, combined)
  - Running MLflow-tracked grid searches over baseline classifiers
  - Three feature-selection experiments: RFECV, Mutual Information, Correlation
  - Visualising feature rankings
  - Aggregating and saving final results
"""

import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from functools import partial
from itertools import product as itertools_product

from tqdm.auto import tqdm
from scipy.stats import spearmanr
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import RFECV, SelectKBest, mutual_info_classif
from xgboost import XGBClassifier

import config
from src.data_io import load_data, PROJECT_ROOT

_TRACKING_DB = os.path.join(PROJECT_ROOT, config.DIRECTORIES["tracking"], "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{_TRACKING_DB}")

_RS = config.ML_SETTINGS["random_state"]
from src.hdlss_models import SklearnBCSVM, SklearnDBDA, SklearnGQDA
from src.baseline_predictive_modelling import prepare_clean_neuro_data

# ---------------------------------------------------------------------------
# Custom transformer — used in run_corr_experimentation
# ---------------------------------------------------------------------------

class CorrelationSelector(BaseEstimator, TransformerMixin):
    """Selects top-k features by absolute Pearson/Spearman correlation with y.
    Fit only on training data to prevent target leakage during CV."""

    def __init__(self, k=5, method="pearson"):
        self.k = k
        self.method = method

    def fit(self, X, y):
        if self.method == "pearson":
            scores = np.array([abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(X.shape[1])])
        else:
            scores = np.array([abs(spearmanr(X[:, i], y).statistic) for i in range(X.shape[1])])
        self.scores_ = np.nan_to_num(scores)
        self.selected_indices_ = np.argsort(self.scores_)[::-1][: self.k]
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_experiment_datasets():
    """
    Loads and prepares the standard feature sets used throughout
    experiments: stats-only, sweeps-only, their combination, and
    the new imputed sweep variations to avoid losing temporal data.

    Returns
    -------
    dict  {label: (df, feature_cols)}
        'stats', 'sweeps_min_common', 'stats_plus_sweeps', 
        'sweeps_imputed_median', 'sweeps_imputed_max'
    """

    # 1. Load raw CSVs from config
    _dataset_keys = [
        ("dataset_for_ml_stats_name",                "stats"),
        ("dataset_for_ml_max_common_name",            "max_common_sweeps"),
        ("dataset_for_ml_median_col_median_name",     "median_neutral"),
        ("dataset_for_ml_almost_max_col_median_name", "almost_max"),
    ]
    for cfg_key, label in _dataset_keys:
        if cfg_key not in config.DATABASES_NAMES:
            raise KeyError(
                f"❌ Error: Config key 'DATABASES_NAMES[\"{cfg_key}\"]' is missing. "
                "Check that config.py is up to date."
            )

    def _load_or_raise(cfg_key, label):
        try:
            return load_data(config.DATABASES_NAMES[cfg_key], input_dir=config.DIRECTORIES["databases_ml"])
        except FileNotFoundError:
            raise FileNotFoundError(
                f"❌ Error: ML dataset '{label}' not found "
                f"(expected file: {config.DATABASES_NAMES[cfg_key]}). "
                "Run '00_create_datasets.ipynb' first to generate all required data files."
            )

    df_stats_raw              = _load_or_raise("dataset_for_ml_stats_name",                "stats")
    df_max_common_sweeps_raw  = _load_or_raise("dataset_for_ml_max_common_name",            "max_common_sweeps")
    df_median_neutral_raw     = _load_or_raise("dataset_for_ml_median_col_median_name",     "median_neutral")
    df_max_neutral_raw        = _load_or_raise("dataset_for_ml_almost_max_col_median_name", "almost_max")

    # 2. Create combined dataset (Stats + Min Common Sweeps)
    sweep_cols = [c for c in df_max_common_sweeps_raw.columns if "Sweep" in c]
    df_combined_raw = pd.concat([df_stats_raw, df_max_common_sweeps_raw[sweep_cols]], axis=1)

    # 3. Prepare clean data for the baselines
    df_stats, features_stats = prepare_clean_neuro_data(df_stats_raw)
    df_sweeps_min, features_sweeps_min = prepare_clean_neuro_data(df_max_common_sweeps_raw)
    df_combined, features_combined = prepare_clean_neuro_data(df_combined_raw)

    # 4. Prepare clean data for the new imputation strategies
    df_sweeps_median, features_sweeps_median = prepare_clean_neuro_data(df_median_neutral_raw)
    df_sweeps_max, features_sweeps_max = prepare_clean_neuro_data(df_max_neutral_raw)

    # 5. Return mapped correctly
    return {
        "stats":                 (df_stats,         features_stats),
        "sweeps_max_common":     (df_sweeps_min,    features_sweeps_min),
        "stats_plus_sweeps":     (df_combined,      features_combined),
        "sweeps_imputed_median": (df_sweeps_median, features_sweeps_median),
        "sweeps_imputed_max":    (df_sweeps_max,    features_sweeps_max),
    }

from sklearn.utils import resample

# ---------------------------------------------------------------------------
# Helper: Diccionarios de Modelos y Parámetros
# ---------------------------------------------------------------------------
def _get_pipelines_and_grids(include_hdlss=config.EXPERIMENT_SETTINGS["include_hdlss"]):
    """
    Devuelve los diccionarios de pipelines y param_grids para no repetir
    código entre la función de Nested CV y la de Bootstrap.
    """
    pipelines = {
        "Decision Tree": Pipeline([("classifier", DecisionTreeClassifier(random_state=_RS))]),
        "Random Forest": Pipeline([("classifier", RandomForestClassifier(random_state=_RS))]),
        "XGBoost":       Pipeline([("classifier", XGBClassifier(eval_metric="auc", random_state=_RS))]),
        "SVM":           Pipeline([("scaler", StandardScaler()), ("classifier", SVC(random_state=_RS))]),
    }
    if include_hdlss:
        pipelines["BC-SVM"] = Pipeline([("scaler", StandardScaler()), ("classifier", SklearnBCSVM())])
        pipelines["DBDA"]   = Pipeline([("scaler", StandardScaler()), ("classifier", SklearnDBDA())])
        pipelines["GQDA"]   = Pipeline([("scaler", StandardScaler()), ("classifier", SklearnGQDA())])

    return pipelines, config.PARAM_GRIDS


# ---------------------------------------------------------------------------
# Main routing function
# ---------------------------------------------------------------------------
def run_mlflow_experiment(
    df: pd.DataFrame,
    feature_cols: list,
    experiment_name: str = "NeuroThesis_Baseline_Modeling",
    target_col: str = "Target",
    include_hdlss: bool = config.EXPERIMENT_SETTINGS["include_hdlss"],
    use_bootstrap: bool = False,
    n_bootstraps: int = config.EXPERIMENT_SETTINGS["bootstrap_iterations"],
    use_loo: bool = True,
):
    """
    Punto de entrada. Llama al motor de validación cruzada anidada tradicional,
    Leave-One-Out, o Bootstrap (.632 OOB) dependiendo de los parámetros.

    use_loo=True  → outer loop is Leave-One-Out (train on N-1, test on 1).
    use_bootstrap → Bootstrap OOB (takes precedence if both True).
    """
    if use_bootstrap:
        return run_mlflow_experiment_bootstrap(
            df, feature_cols, experiment_name, target_col, include_hdlss, n_bootstraps
        )
    else:
        return run_mlflow_experiment_kfold(
            df, feature_cols, experiment_name, target_col, include_hdlss, use_loo=use_loo
        )


# =========================================================================
# LÓGICA ORIGINAL: NESTED CROSS-VALIDATION (K-Fold)
# =========================================================================
def run_mlflow_experiment_kfold(
    df: pd.DataFrame,
    feature_cols: list,
    experiment_name: str = "NeuroThesis_Baseline_Modeling",
    target_col: str = "Target",
    include_hdlss: bool = config.EXPERIMENT_SETTINGS["include_hdlss"],
    use_loo: bool = False,
):
    X = df[feature_cols].values
    y = df[target_col].values
    n_samples = len(y)

    pipelines, param_grids = _get_pipelines_and_grids(include_hdlss)
    scoring_metrics = config.EXPERIMENT_SETTINGS["scoring_metrics"]

    mlflow.set_experiment(experiment_name)

    if use_loo:
        # --- True Leave-One-Out ---
        # No inner CV: fit with default pipeline params on N-1 samples, predict on 1.
        # Metrics are computed from all accumulated predictions (not fold averages).
        loo = LeaveOneOut()
        print(f"Starting experiment (LOO Mode): {experiment_name}\n")

        model_bar = tqdm(pipelines.items(), desc="Models", unit="model")
        for model_name, pipeline in model_bar:
            model_bar.set_postfix({"current": model_name})
            all_y_true, all_y_pred = [], []

            with mlflow.start_run(run_name=model_name):
                for train_idx, test_idx in tqdm(
                    loo.split(X), total=n_samples,
                    desc=f"  {model_name}", unit="fold", leave=False
                ):
                    X_tr, X_te = X[train_idx], X[test_idx]
                    y_tr, y_te = y[train_idx], y[test_idx]

                    model = clone(pipeline)
                    model.fit(X_tr, y_tr)
                    all_y_true.append(y_te[0])
                    all_y_pred.append(model.predict(X_te)[0])

                loo_acc = float(accuracy_score(all_y_true, all_y_pred))
                loo_f1  = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))

                final_model = clone(pipeline).fit(X, y)
                mlflow.log_metric("loo_accuracy", loo_acc)
                mlflow.log_metric("loo_f1", loo_f1)
                mlflow.set_tag("cv_mode", "LOO")
                mlflow.sklearn.log_model(final_model, name=f"{model_name}_best_model")

                tqdm.write(f"  ✓ {model_name:<15} Accuracy={loo_acc:.4f}  F1={loo_f1:.4f}")

    else:
        # --- Nested CV (outer KFold + inner GridSearchCV) ---
        N_OUTER  = config.EXPERIMENT_SETTINGS["cv_outer_splits"]
        N_INNER  = config.EXPERIMENT_SETTINGS["cv_inner_splits"]
        outer_cv = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=_RS)
        inner_cv = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=_RS)
        print(f"Starting experiment (Nested CV Mode): {experiment_name}\n")

        model_bar = tqdm(pipelines.items(), desc="Models", unit="model")
        for model_name, pipeline in model_bar:
            grid = param_grids[model_name]

            if isinstance(grid, list):
                n_combos = sum(len(list(itertools_product(*g.values()))) for g in grid)
            else:
                n_combos = max(1, len(list(itertools_product(*grid.values()))) if grid else 1)

            n_fits = n_combos * N_INNER * (N_OUTER + 1)
            model_bar.set_postfix({"current": model_name, "total_fits": n_fits})

            with mlflow.start_run(run_name=model_name):
                outer_accs, outer_f1s = [], []

                with tqdm(total=n_fits, desc=f"  {model_name}", unit="fit", leave=False) as fit_bar:
                    for train_idx, test_idx in outer_cv.split(X, y):
                        X_tr, X_te = X[train_idx], X[test_idx]
                        y_tr, y_te = y[train_idx], y[test_idx]

                        gs = GridSearchCV(
                            estimator=clone(pipeline), param_grid=grid, cv=inner_cv,
                            scoring=scoring_metrics, refit=config.EXPERIMENT_SETTINGS["refit_metric"],
                            n_jobs=config.ML_SETTINGS["n_jobs"], verbose=0,
                        )
                        gs.fit(X_tr, y_tr)
                        fit_bar.update(n_combos * N_INNER)

                        y_pred = gs.best_estimator_.predict(X_te)
                        outer_accs.append(accuracy_score(y_te, y_pred))
                        outer_f1s.append(f1_score(y_te, y_pred, average="macro", zero_division=0))

                    final_gs = GridSearchCV(
                        estimator=clone(pipeline), param_grid=grid, cv=inner_cv,
                        scoring=scoring_metrics, refit=config.EXPERIMENT_SETTINGS["refit_metric"],
                        n_jobs=config.ML_SETTINGS["n_jobs"], verbose=0,
                    )
                    final_gs.fit(X, y)
                    fit_bar.update(n_combos * N_INNER)

                nested_acc = float(np.mean(outer_accs))
                nested_f1  = float(np.mean(outer_f1s))

                mlflow.log_params(final_gs.best_params_)
                mlflow.log_metric("nested_cv_accuracy", nested_acc)
                mlflow.log_metric("nested_cv_f1", nested_f1)
                mlflow.set_tag("cv_mode", "Nested CV")
                mlflow.sklearn.log_model(final_gs.best_estimator_, name=f"{model_name}_best_model")

                tqdm.write(f"  ✓ {model_name:<15} Accuracy={nested_acc:.4f}  F1={nested_f1:.4f}")


# ---------------------------------------------------------------------------
# Nueva función: BOOTSTRAP EXPERIMENTATION
# ---------------------------------------------------------------------------
def run_mlflow_experiment_bootstrap(
    df: pd.DataFrame,
    feature_cols: list,
    experiment_name: str,
    target_col: str,
    include_hdlss: bool,
    n_bootstraps: int
):
    """
    Ejecuta el pipeline utilizando muestras Bootstrap Estratificadas (con reemplazo) 
    para evaluar el modelo en los datos Out-Of-Bag (OOB).
    """
    X = df[feature_cols].values
    y = df[target_col].values

    pipelines, param_grids = _get_pipelines_and_grids(include_hdlss)
    
    inner_cv = StratifiedKFold(n_splits=config.EXPERIMENT_SETTINGS["cv_inner_splits"], shuffle=True, random_state=_RS)
    scoring_metrics = config.EXPERIMENT_SETTINGS["scoring_metrics"]

    mlflow.set_experiment(experiment_name)
    print(f"Starting experiment (Bootstrap Mode, N={n_bootstraps}): {experiment_name}\n")

    model_bar = tqdm(pipelines.items(), desc="Models", unit="model")
    for model_name, pipeline in model_bar:
        grid = param_grids[model_name]
        
        with mlflow.start_run(run_name=f"{model_name}_bootstrap"):
            oob_accs, oob_f1s = [], []

            # Progress bar para las iteraciones de bootstrap
            with tqdm(total=n_bootstraps, desc=f"  {model_name} (OOB)", unit="boot", leave=False) as boot_bar:
                for b in range(n_bootstraps):
                    # 1. Crear Bootstrap Estratificado manual para evitar pérdida de clases
                    train_idx = []
                    for c in np.unique(y):
                        c_idx = np.where(y == c)[0]
                        # resample hace el muestreo con reemplazo
                        train_idx.extend(resample(c_idx, random_state=_RS + b + c))
                    
                    train_idx = np.array(train_idx)
                    # Out-Of-Bag: Los índices que nunca fueron seleccionados en esta iteración
                    test_idx = np.array(list(set(range(len(y))) - set(train_idx)))
                    
                    X_tr, X_te = X[train_idx], X[test_idx]
                    y_tr, y_te = y[train_idx], y[test_idx]

                    # 2. Bucle Interno: Buscar mejores parámetros con los datos de entrenamiento Bootstrap
                    gs = GridSearchCV(
                        estimator=clone(pipeline), param_grid=grid, cv=inner_cv,
                        scoring=scoring_metrics, refit=config.EXPERIMENT_SETTINGS["refit_metric"], n_jobs=config.ML_SETTINGS["n_jobs"], verbose=0,
                    )
                    gs.fit(X_tr,
                            y_tr)

                    # 3. Examen Final: Evaluar el modelo en los datos OOB (Out-Of-Bag)
                    y_pred = gs.best_estimator_.predict(X_te)
                    oob_accs.append(accuracy_score(y_te, y_pred))
                    oob_f1s.append(f1_score(y_te, y_pred, average="macro"))
                    
                    boot_bar.update(1)

            # 4. Ajuste final con TODOS los datos para extraer el mejor modelo y parámetros globales
            final_gs = GridSearchCV(
                estimator=clone(pipeline), param_grid=grid, cv=inner_cv,
                scoring=scoring_metrics, refit=config.EXPERIMENT_SETTINGS["refit_metric"], n_jobs=config.ML_SETTINGS["n_jobs"], verbose=0,
            )
            final_gs.fit(X, y)

            # Promedio de las 100 notas OOB
            final_oob_acc = float(np.mean(oob_accs))
            final_oob_f1  = float(np.mean(oob_f1s))
            
            # Calculamos también la desviación estándar para ver la robustez
            std_oob_f1 = float(np.std(oob_f1s))

            mlflow.log_params(final_gs.best_params_)
            
            # Guardamos las métricas con un nombre distinto para saber que vienen de Bootstrap
            mlflow.log_metric("oob_cv_accuracy", final_oob_acc)
            mlflow.log_metric("oob_cv_f1", final_oob_f1)
            mlflow.log_metric("oob_cv_f1_std", std_oob_f1)
            mlflow.sklearn.log_model(final_gs.best_estimator_, name=f"{model_name}_best_model")

            tqdm.write(f"  ✓ {model_name:<15} OOB Accuracy={final_oob_acc:.4f}  OOB F1={final_oob_f1:.4f} ± {std_oob_f1:.4f}")

# ---------------------------------------------------------------------------
# Results viewer
# ---------------------------------------------------------------------------

def view_best_mlflow_results(experiment_name, sort_by="f1", data_label="", features=None, metric_prefix="nested"):
    """
    Queries MLflow for a given experiment, sorts the runs by CV score, and
    displays a clean table in the notebook.

    Parameters
    ----------
    experiment_name : str
    sort_by : str        "f1" (default) or "accuracy"
    data_label : str     Descriptive label added as the first column.
    features : list | None
        When provided, a "Features" column is added showing the feature names
        used in this experiment as a comma-separated string.
    metric_prefix : str
        "nested" (default, LOO) or "oob" (bootstrap). Controls which logged
        metrics are read: nested_cv_accuracy/nested_cv_f1 vs oob_cv_accuracy/oob_cv_f1.

    Returns
    -------
    pd.DataFrame
    """
    from IPython.display import display

    runs_df = mlflow.search_runs(experiment_names=[experiment_name])
    if runs_df.empty:
        print(f"No runs found for experiment: {experiment_name}")
        return pd.DataFrame()

    acc_col = f"metrics.{metric_prefix}_cv_accuracy"
    f1_col  = f"metrics.{metric_prefix}_cv_f1"
    base_cols = ["tags.mlflow.runName", acc_col, f1_col]
    param_cols = [c for c in runs_df.columns if c.startswith("params.")]
    cols_to_keep = [c for c in (base_cols + param_cols) if c in runs_df.columns]

    clean_df = runs_df[cols_to_keep].copy()
    rename_map = {
        "tags.mlflow.runName": "Model",
        acc_col:               "CV_Accuracy",
        f1_col:                "CV_F1_Score",
    }
    rename_map.update({c: c.replace("params.", "") for c in param_cols})
    clean_df.rename(columns=rename_map, inplace=True)

    sort_col = "CV_F1_Score" if sort_by.lower() == "f1" else "CV_Accuracy"
    result = (
        clean_df
        .sort_values(by=sort_col, ascending=False)
        .dropna(subset=["CV_F1_Score"])
        .reset_index(drop=True)
        .fillna("-")
    )
    result.insert(0, "Data", data_label)
    if features is not None:
        result.insert(1, "Features", ", ".join(features))

    print(f"\n--- Top Baseline Models ({data_label}) Sorted by CV {sort_by.upper()} ---")
    display(result)
    return result


# ---------------------------------------------------------------------------
# Feature selection — RFECV
# ---------------------------------------------------------------------------

def run_rfecv_experimentation(df_dict, experiment_name="NeuroThesis_RFECV_Experimentation"):
    """
    Runs Recursive Feature Elimination with Cross-Validation (RFECV) across
    multiple datasets, estimators, scoring metrics, and step sizes.
    Each combination is an independent MLflow run.

    Parameters
    ----------
    df_dict : dict  {label: (df, feature_cols)}

    Returns
    -------
    dict  keys: features, dataset, score, run_name, n_features
    """
    _fs = config.FEATURE_SELECTION_ESTIMATORS
    estimators = {
        "RandomForest": RandomForestClassifier(**_fs["RandomForest"], random_state=_RS),
        "XGBoost":      XGBClassifier(**_fs["XGBoost"], random_state=_RS),
    }
    scoring_options = list(config.EXPERIMENT_SETTINGS["scoring_metrics"].values())
    step_options    = config.EXPERIMENT_SETTINGS["rfecv_step_options"]
    cv_inner = StratifiedKFold(n_splits=config.EXPERIMENT_SETTINGS["cv_inner_splits"], shuffle=True, random_state=_RS)

    mlflow.set_experiment(experiment_name)
    best = {"score": -1, "features": None, "dataset": None, "run_name": None, "n_features": None}

    combinations = [
        (ds_label, df, feature_cols, est_name, estimator, scoring, step)
        for ds_label, (df, feature_cols) in df_dict.items()
        for est_name, estimator in estimators.items()
        for scoring in scoring_options
        for step in step_options
    ]

    for ds_label, df, feature_cols, est_name, estimator, scoring, step in tqdm(combinations, desc="RFECV runs", unit="run"):
        run_name = f"{ds_label}__{est_name}__{scoring}__step{step}"
        X = df[feature_cols].values
        y = df["Target"].values

        with mlflow.start_run(run_name=run_name):
            # Nested CV: outer loop gives unbiased score; RFECV acts as the inner step.
            outer_cv_rfecv = StratifiedKFold(n_splits=config.EXPERIMENT_SETTINGS["cv_outer_splits"], shuffle=True, random_state=_RS)
            outer_scores = []

            for train_idx, test_idx in outer_cv_rfecv.split(X, y):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]
                sel = RFECV(estimator=clone(estimator), step=step, cv=cv_inner, scoring=scoring, n_jobs=config.ML_SETTINGS["n_jobs"])
                sel.fit(X_tr, y_tr)
                y_pred = sel.predict(X_te)
                if scoring == "accuracy":
                    outer_scores.append(accuracy_score(y_te, y_pred))
                else:
                    outer_scores.append(f1_score(y_te, y_pred, average="macro"))

            best_cv_score = float(np.mean(outer_scores))

            # Final RFECV on all data — for stable feature names and logging only.
            final_selector = RFECV(estimator=clone(estimator), step=step, cv=cv_inner, scoring=scoring, n_jobs=config.ML_SETTINGS["n_jobs"])
            final_selector.fit(X, y)
            selected = [f for f, s in zip(feature_cols, final_selector.support_) if s]

            mlflow.log_params({
                "dataset": ds_label, "estimator": est_name,
                "scoring": scoring,  "step": step,
                "n_features_input": len(feature_cols),
                "n_features_selected": final_selector.n_features_,
            })
            mlflow.log_metric("nested_cv_score", best_cv_score)
            mlflow.set_tag("selected_features", str(selected))

            tqdm.write(f"  {run_name}: {final_selector.n_features_} features, score={best_cv_score:.4f}")

            if best_cv_score > best["score"]:
                best = {"score": best_cv_score, "features": selected,
                        "dataset": ds_label, "run_name": run_name,
                        "n_features": final_selector.n_features_}

    tqdm.write(f"\nBest: {best['run_name']}  score={best['score']:.4f}  n_features={best['n_features']}")
    return best


# ---------------------------------------------------------------------------
# Feature selection — Mutual Information
# ---------------------------------------------------------------------------

def run_mi_experimentation(
    df_dict,
    experiment_name="NeuroThesis_MI_Experimentation",
    discrete_features=False,
):
    """
    Ranks features by Mutual Information with the target, then evaluates
    top-k subsets (k ∈ {3,5,7,10,15}) via cross-validation across datasets,
    estimators, and scoring metrics.
    Each combination is an independent MLflow run.

    Feature selection happens *inside* the CV pipeline (SelectKBest) to avoid
    data leakage.  MI is also pre-computed on raw (unscaled) data once per
    dataset for display/logging purposes only — it does not influence the CV
    metric.

    Parameters
    ----------
    df_dict : dict  {label: (df, feature_cols)}
    discrete_features : bool or array-like of bool
        Passed to mutual_info_classif.  Set True for count/frequency features;
        False (default) for continuous electrophysiology measurements.

    Returns
    -------
    dict  keys: features, dataset, score, run_name, n_features, mi_scores
    """
    k_values        = config.EXPERIMENT_SETTINGS["feature_selection_k_values"]
    scoring_options = list(config.EXPERIMENT_SETTINGS["scoring_metrics"].values())
    cv_inner = StratifiedKFold(n_splits=config.EXPERIMENT_SETTINGS["cv_inner_splits"], shuffle=True, random_state=_RS)
    _fs = config.FEATURE_SELECTION_ESTIMATORS
    evaluators = {
        "XGBoost":      XGBClassifier(**_fs["XGBoost"], random_state=_RS),
        "RandomForest": RandomForestClassifier(**_fs["RandomForest"], random_state=_RS),
    }

    # Scorer with fixed kwargs — used both in SelectKBest and for display cache
    mi_scorer = partial(mutual_info_classif, discrete_features=discrete_features, random_state=_RS)

    mlflow.set_experiment(experiment_name)
    best = {"score": -1, "features": None, "dataset": None, "run_name": None, "n_features": None, "mi_scores": None}

    # Pre-compute MI on raw (unscaled) full data — for display/logging only, NOT for evaluation
    mi_cache = {}
    for ds_label, (df, feature_cols) in df_dict.items():
        X_raw = df[feature_cols].values
        mi_scores = mi_scorer(X_raw, df["Target"].values)
        mi_cache[ds_label] = (mi_scores, list(feature_cols))
        tqdm.write(f"  MI computed for '{ds_label}': {len(feature_cols)} features")

    combinations = [
        (ds_label, df, feature_cols, k, est_name, estimator, scoring)
        for ds_label, (df, feature_cols) in df_dict.items()
        for k in k_values
        for est_name, estimator in evaluators.items()
        for scoring in scoring_options
        if k <= len(feature_cols)
    ]

    for ds_label, df, feature_cols, k, est_name, _estimator, scoring in tqdm(combinations, desc="MI runs", unit="run"):
        run_name = f"{ds_label}__top{k}__{est_name}__{scoring}"
        X_raw = df[feature_cols].values
        y     = df["Target"].values

        # SelectKBest inside the pipeline ensures MI is re-fitted on each training
        # fold — no leakage from test samples into feature ranking
        pipeline = Pipeline([
            ("selector",   SelectKBest(score_func=mi_scorer, k=k)),
            ("classifier", clone(evaluators[est_name])),
        ])
        mean_cv = cross_val_score(pipeline, X_raw, y, cv=cv_inner, scoring=scoring, n_jobs=config.ML_SETTINGS["n_jobs"]).mean()

        # Which features would be selected on the full dataset (informational only)
        mi_scores, f_names = mi_cache[ds_label]
        top_k_idx = np.argsort(mi_scores)[::-1][:k]
        selected  = [f_names[i] for i in sorted(top_k_idx)]

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "dataset": ds_label, "k": k, "estimator": est_name, "scoring": scoring,
                "n_features_input": len(feature_cols), "n_features_selected": k,
                "discrete_features": str(discrete_features),
            })
            mlflow.log_metric("best_cv_score", mean_cv)
            mlflow.set_tag("selected_features", str(selected))

        tqdm.write(f"  {run_name}: score={mean_cv:.4f}")

        if mean_cv > best["score"]:
            best = {
                "score": mean_cv, "features": selected,
                "dataset": ds_label, "run_name": run_name, "n_features": k,
                "mi_scores": dict(sorted(
                    {f: round(mi_scores[f_names.index(f)], 4) for f in selected}.items(),
                    key=lambda x: x[1], reverse=True,
                )),
            }

    tqdm.write(f"\nBest: {best['run_name']}  score={best['score']:.4f}  n_features={best['n_features']}")
    return best


def plot_mi_ranking(best_biomarkers, datasets):
    """
    Bar chart of all features ranked by Mutual Information score for the
    winning dataset. Selected features are highlighted in blue.

    Parameters
    ----------
    best_biomarkers : dict   output of run_mi_experimentation
    datasets : dict          {label: (df, feature_cols)}
    """
    ds_label = best_biomarkers["dataset"]
    df_vis, f_cols_vis = datasets[ds_label]
    # Raw (unscaled) data: scaling distorts k-NN distances used by MI estimator
    mi_all = mutual_info_classif(
        df_vis[f_cols_vis].values,
        df_vis["Target"].values, random_state=_RS,
    )
    sorted_idx     = np.argsort(mi_all)[::-1]
    sorted_features = [f_cols_vis[i] for i in sorted_idx]
    sorted_scores   = mi_all[sorted_idx]
    selected_set    = set(best_biomarkers["features"])
    colors = ["steelblue" if f in selected_set else "lightgray" for f in sorted_features]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(sorted_features)), sorted_scores, color=colors)
    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=90, fontsize=7)
    ax.set_ylabel("Mutual Information Score")
    ax.set_title(f"MI Feature Ranking — {ds_label}  (blue = selected top-{best_biomarkers['n_features']})")
    ax.set_xlim(-0.5, len(sorted_features) - 0.5)
    ax.legend(handles=[
        mpatches.Patch(color="steelblue", label="Selected"),
        mpatches.Patch(color="lightgray",  label="Not selected"),
    ], loc="upper right")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Feature selection — Target Correlation
# ---------------------------------------------------------------------------

def run_corr_experimentation(df_dict, experiment_name="NeuroThesis_Corr_Experimentation"):
    """
    Ranks features by absolute Pearson or Spearman correlation with the
    target, then evaluates top-k subsets (k ∈ {3,5,7,10,15}) via
    cross-validation across datasets, methods, estimators, and scoring metrics.
    Each combination is an independent MLflow run.

    Parameters
    ----------
    df_dict : dict  {label: (df, feature_cols)}

    Returns
    -------
    dict  keys: features, dataset, score, run_name, n_features, corr_method, corr_scores
    """
    k_values        = config.EXPERIMENT_SETTINGS["feature_selection_k_values"]
    corr_methods    = config.EXPERIMENT_SETTINGS["corr_methods"]
    scoring_options = list(config.EXPERIMENT_SETTINGS["scoring_metrics"].values())
    cv_inner = StratifiedKFold(n_splits=config.EXPERIMENT_SETTINGS["cv_inner_splits"], shuffle=True, random_state=_RS)
    _fs = config.FEATURE_SELECTION_ESTIMATORS
    evaluators = {
        "XGBoost":      XGBClassifier(**_fs["XGBoost"], random_state=_RS),
        "RandomForest": RandomForestClassifier(**_fs["RandomForest"], random_state=_RS),
    }

    mlflow.set_experiment(experiment_name)
    best = {"score": -1, "features": None, "dataset": None, "run_name": None,
            "n_features": None, "corr_method": None, "corr_scores": None}

    # Precompute Pearson and Spearman scores once per dataset
    corr_cache = {}
    for ds_label, (df, feature_cols) in df_dict.items():
        X, y = df[feature_cols].values, df["Target"].values
        f_names = list(feature_cols)
        pearson  = np.nan_to_num(np.array([abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(X.shape[1])]))
        spearman = np.nan_to_num(np.array([abs(spearmanr(X[:, i], y).statistic) for i in range(X.shape[1])]))
        corr_cache[ds_label] = {"pearson": (pearson, f_names), "spearman": (spearman, f_names)}
        tqdm.write(f"  Correlations computed for '{ds_label}': {len(feature_cols)} features")

    combinations = [
        (ds_label, df, feature_cols, method, k, est_name, estimator, scoring)
        for ds_label, (df, feature_cols) in df_dict.items()
        for method in corr_methods
        for k in k_values
        for est_name, estimator in evaluators.items()
        for scoring in scoring_options
        if k <= len(feature_cols)
    ]

    for ds_label, df, feature_cols, method, k, est_name, estimator, scoring in tqdm(combinations, desc="Corr runs", unit="run"):
        run_name = f"{ds_label}__{method}__top{k}__{est_name}__{scoring}"

        # CorrelationSelector inside the pipeline: correlation is fitted only on each
        # training fold, so test samples never influence feature ranking.
        # No StandardScaler: all evaluators here (XGBoost, RandomForest) are tree-based
        # and scale-invariant, so scaling adds computation without benefit.
        pipeline = Pipeline([
            ("selector",   CorrelationSelector(k=k, method=method)),
            ("classifier", clone(evaluators[est_name])),
        ])
        mean_cv = cross_val_score(
            pipeline, df[feature_cols].values, df["Target"].values,
            cv=cv_inner, scoring=scoring, n_jobs=config.ML_SETTINGS["n_jobs"],
        ).mean()

        # Informational only: feature names derived from full-data correlation (for logging).
        corr_scores, f_names = corr_cache[ds_label][method]
        top_k_idx = np.argsort(corr_scores)[::-1][:k]
        selected  = [f_names[i] for i in sorted(top_k_idx)]

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "dataset": ds_label, "corr_method": method, "k": k,
                "estimator": est_name, "scoring": scoring,
                "n_features_input": len(feature_cols), "n_features_selected": k,
            })
            mlflow.log_metric("nested_cv_score", mean_cv)
            mlflow.set_tag("selected_features", str(selected))

        tqdm.write(f"  {run_name}: score={mean_cv:.4f}")

        if mean_cv > best["score"]:
            best = {
                "score": mean_cv, "features": selected,
                "dataset": ds_label, "run_name": run_name,
                "n_features": k, "corr_method": method,
                "corr_scores": dict(sorted(
                    {f: round(corr_scores[f_names.index(f)], 4) for f in selected}.items(),
                    key=lambda x: x[1], reverse=True,
                )),
            }

    tqdm.write(f"\nBest: {best['run_name']}  score={best['score']:.4f}  n_features={best['n_features']}")
    return best


def plot_corr_ranking(best_biomarkers_corr, datasets):
    """
    Bar chart of all features ranked by absolute target correlation for the
    winning dataset and method. Selected features are highlighted in blue.

    Parameters
    ----------
    best_biomarkers_corr : dict   output of run_corr_experimentation
    datasets : dict               {label: (df, feature_cols)}
    """
    ds_label    = best_biomarkers_corr["dataset"]
    best_method = best_biomarkers_corr["corr_method"]
    df_vis, f_cols_vis = datasets[ds_label]
    X_vis = df_vis[f_cols_vis].values
    y_vis = df_vis["Target"].values

    if best_method == "pearson":
        corr_all = np.nan_to_num(np.array([abs(np.corrcoef(X_vis[:, i], y_vis)[0, 1]) for i in range(X_vis.shape[1])]))
    else:
        corr_all = np.nan_to_num(np.array([abs(spearmanr(X_vis[:, i], y_vis).statistic) for i in range(X_vis.shape[1])]))

    sorted_idx      = np.argsort(corr_all)[::-1]
    sorted_features = [f_cols_vis[i] for i in sorted_idx]
    sorted_scores   = corr_all[sorted_idx]
    selected_set    = set(best_biomarkers_corr["features"])
    colors = ["steelblue" if f in selected_set else "lightgray" for f in sorted_features]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(sorted_features)), sorted_scores, color=colors)
    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=90, fontsize=7)
    ax.set_ylabel(f"|{best_method.capitalize()} r| with Target")
    ax.set_title(
        f"Target Correlation Ranking ({best_method.capitalize()}) — {ds_label}  "
        f"(blue = selected top-{best_biomarkers_corr['n_features']})"
    )
    ax.set_xlim(-0.5, len(sorted_features) - 0.5)
    ax.legend(handles=[
        mpatches.Patch(color="steelblue", label="Selected"),
        mpatches.Patch(color="lightgray",  label="Not selected"),
    ], loc="upper right")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------

def print_best_biomarkers(best, method="MI"):
    """
    Prints a human-readable summary of the best feature set returned by a
    feature-selection experiment.

    Parameters
    ----------
    best : dict   output of run_rfecv_experimentation, run_mi_experimentation,
                  or run_corr_experimentation
    method : str  "RFECV", "MI", or "Corr"
    """
    print(f"\nBest run : {best['run_name']}")
    print(f"Dataset  : {best['dataset']}  |  Score: {best['score']:.4f}  |  N features: {best['n_features']}")
    if method == "Corr":
        print(f"Corr method: {best.get('corr_method', '')}")

    score_key  = {"RFECV": None, "MI": "mi_scores", "Corr": "corr_scores"}[method]
    score_label = {"RFECV": "", "MI": "MI", "Corr": "|r|"}[method]

    print("\nSelected biomarkers:")
    if score_key and best.get(score_key):
        for f, s in best[score_key].items():
            print(f"  - {f:<35} {score_label} = {s:.4f}")
    else:
        for f in best["features"]:
            print(f"  - {f}")


# ---------------------------------------------------------------------------
# Results aggregation
# ---------------------------------------------------------------------------

def combine_and_display_results(*result_dfs):
    """
    Combines multiple per-experiment results DataFrames (from
    view_best_mlflow_results) into one master table sorted by CV F1-Score.

    Parameters
    ----------
    *result_dfs : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    from IPython.display import display

    non_empty = [df for df in result_dfs if not df.empty]
    master = (
        pd.concat(non_empty, ignore_index=True)
        .sort_values(by="CV_F1_Score", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 60)
    print("GLOBAL BEST MODELS ACROSS ALL FEATURE ENGINEERING APPROACHES")
    print("=" * 60)
    display(master)
    return master
