"""
NeuroThesis Pipeline - Work Package 4: Predictive Modelling (Clean Data)
Author: Naroa Iparraguirre Villar
Description: Evaluates baseline classifiers (Decision Tree, Random Forest, XGBoost) 
using standard Leave-One-Out (LOO) cross-validation on independent biological samples.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from collections import Counter

from src.hdlss_models import BiasCorrectedSVM, DBDA, GQDA

def prepare_clean_neuro_data(df: pd.DataFrame):
    """
    Prepares the pre-cleaned dataframe by isolating the feature matrix 
    from the target labels.
    """
    print("Preparing clean dataset...")
        
    # Isolate the feature columns by dropping metadata and targets
    cols_to_drop = ['Cell_ID', 'Target', 'Phenotype']
    feature_cols = [col for col in df.columns if col not in cols_to_drop]
    
    print(f"Extracted {len(feature_cols)} electrophysiological features.")
    return df, feature_cols

def evaluate_loo_classifiers(df: pd.DataFrame, feature_cols: list):
    """
    Trains and evaluates classifiers using standard Leave-One-Out cross-validation.
    Assumes each row is an independent biological sample.
    """
    X = df[feature_cols]
    y = df['Target']
    
    # Initialize the baseline models
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42), 
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42, n_jobs=-1),
        "SVM": SVC(kernel='rbf', random_state=42) 
    }

    # Data structure to accumulate metrics across all LOO splits
    results = {name: {"accuracy": [], "cm": np.zeros((2, 2))} for name in models.keys()}
    loo = LeaveOneOut()

    num_samples = loo.get_n_splits(X)
    print(f"\nStarting standard LOO Cross-Validation across {num_samples} distinct samples...")

    for train_idx, test_idx in tqdm(loo.split(X), total=num_samples, desc="Processing LOO Folds"):        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        for name, model in models.items():
            try:
                # 1. Train on N-1 samples
                model.fit(X_train, y_train)

                # 2. Predict on the 1 unseen sample
                y_pred = model.predict(X_test)

                # 3. Calculate and store metrics
                # Note: For standard LOO (test set size = 1), Accuracy is either 0 or 1 per fold.
                results[name]["accuracy"].append(accuracy_score(y_test, y_pred))
                results[name]["cm"] += confusion_matrix(y_test, y_pred, labels=[0, 1])
            except Exception as e:
                print(
                    f"⚠️ Warning: Model '{name}' failed at fold (test sample index {test_idx[0]}): {e}. "
                    "This fold is excluded from the final metrics."
                )
        
    return results, models


def evaluate_loo_classifiers_hdlss(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "Target",
    bcsvm_kernel: str = "rbf",
    bcsvm_gamma="gamma_0",
    bcsvm_C: float = 1e12,
    labels_order=None,
    verbose: bool = True
):
    """
    Evaluate HDLSS classifiers with Leave-One-Out cross-validation.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe where each row is one sample.
    feature_cols : list
        Feature column names.
    target_col : str, default="Target"
        Target column name.
    bcsvm_kernel : str, default="rbf"
        Kernel for BiasCorrectedSVM.
    bcsvm_gamma : float | str, default="gamma_0"
        Gamma for BiasCorrectedSVM.
    bcsvm_C : float, default=1e12
        Regularization parameter for BiasCorrectedSVM.
    labels_order : list | None
        Optional fixed label order for confusion matrices.
        If None, inferred from sorted unique labels.
    verbose : bool, default=True
        Whether to print progress/info.

    Returns
    -------
    results : dict
        Per-model metrics and predictions.
    fitted_models_last_fold : dict
        Last fitted BC-SVM instance; DBDA/GQDA are function-based so stored as callables.
    """

    X_df = df[feature_cols]
    # y = df[target_col].to_numpy()
    y = df["Target"].to_numpy()

    if labels_order is None:
        labels_order = sorted(np.unique(y))

    if len(labels_order) < 2:
        raise ValueError("At least two classes are required for classification.")

    class_counts = Counter(y)

    # For LOO, each training fold removes one sample.
    # DBDA/GQDA need >1 training sample per class, so each class must have at least 3 total samples
    # to guarantee at least 2 remain in every fold.
    too_small = {cls: cnt for cls, cnt in class_counts.items() if cnt < 3}
    if too_small:
        class_info = ", ".join([f"group {cls}: {cnt} sample(s)" for cls, cnt in too_small.items()])
        raise ValueError(
            f"❌ Error: Not enough samples per group for Leave-One-Out validation. "
            f"Each group needs at least 3 samples, but you have: {class_info}. "
            "Add more data or use a different validation strategy."
        )

    models = {
        "BC-SVM": lambda: BiasCorrectedSVM(kernel=bcsvm_kernel, gamma=bcsvm_gamma, C=bcsvm_C),
        "DBDA": DBDA,
        "GQDA": GQDA,
    }

    results = {
        name: {
            "accuracy": [],
            "cm": np.zeros((len(labels_order), len(labels_order)), dtype=int),
            "y_true": [],
            "y_pred": []
        }
        for name in models.keys()
    }

    loo = LeaveOneOut()
    n_splits = loo.get_n_splits(X_df)

    if verbose:
        print(f"\nStarting HDLSS Leave-One-Out CV across {n_splits} samples...")
        print(f"Class distribution: {dict(class_counts)}")
        print(f"Labels order: {labels_order}")

    fitted_models_last_fold = {
        "BC-SVM": None,
        "DBDA": DBDA,
        "GQDA": GQDA
    }

    for train_idx, test_idx in tqdm(
        loo.split(X_df),
        total=n_splits,
        desc="Processing HDLSS LOO Folds",
        disable=not verbose
    ):
        X_train_df, X_test_df = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Convert from (samples, features) to (features, samples)
        train_X = X_train_df.to_numpy().T
        test_X = X_test_df.to_numpy().T

        # Safety check inside fold for DBDA/GQDA
        fold_counts = Counter(y_train)
        if any(cnt <= 1 for cnt in fold_counts.values()):
            fold_info = ", ".join([f"group {cls}: {cnt}" for cls, cnt in fold_counts.items()])
            raise ValueError(
                f"❌ Error: A Leave-One-Out fold ended up with only 1 sample in a group, "
                f"which DBDA/GQDA cannot train on. Fold class counts: {fold_info}. "
                "This usually means the dataset is too small — add more samples."
            )

        for name, model in models.items():
            if name == "BC-SVM":
                clf = model()
                clf.fit(train_X, y_train)
                y_pred = np.asarray(clf.predict(test_X)).ravel()
                fitted_models_last_fold["BC-SVM"] = clf

            elif name == "DBDA":
                y_pred = np.asarray(model(train_X, y_train, test_X, option=False)).ravel()

            elif name == "GQDA":
                y_pred = np.asarray(model(train_X, y_train, test_X, option=False)).ravel()

            results[name]["accuracy"].append(accuracy_score(y_test, y_pred))
            results[name]["cm"] += confusion_matrix(y_test, y_pred, labels=labels_order)
            results[name]["y_true"].extend(y_test.tolist())
            results[name]["y_pred"].extend(y_pred.tolist())

    for name in results:
        results[name]["mean_accuracy"] = float(np.mean(results[name]["accuracy"]))
        results[name]["std_accuracy"] = float(np.std(results[name]["accuracy"]))
        results[name]["n_folds"] = len(results[name]["accuracy"])

    return results, fitted_models_last_fold


def print_final_aggregated_results(results, models):
    # --- Print Final Aggregated Results ---
    print("\n" + "="*50)
    print("FINAL AGGREGATED LOO RESULTS")
    print("="*50)
    
    for name in models.keys():
        mean_acc = np.mean(results[name]["accuracy"])
        total_cm = results[name]["cm"]
        
        # Calculate global precision, recall, and F1 from the aggregated confusion matrix
        tn, fp, fn, tp = total_cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        global_f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        print(f"\n--- Model: {name} ---")
        print(f"Mean Accuracy:       {mean_acc:.4f}")
        print(f"Global F1-Score:     {global_f1:.4f}")
        print("\nAggregated Confusion Matrix:")
        print(f"                    Predicted Control | Predicted Pathological")
        print(f"True Control        {int(total_cm[0,0]):<17} | {int(total_cm[0,1])}")
        print(f"True Pathological   {int(total_cm[1,0]):<17} | {int(total_cm[1,1])}")

def plot_metrics(results, models):
    mean_accuracies = []
    f1_scores = []
    
    # Calculate metrics cleanly loop-by-loop
    for name in models.keys():
        # 1. Accuracy
        mean_accuracies.append(np.mean(results[name]["accuracy"]))
        
        # 2. F1-Score
        total_cm = results[name]["cm"]
        tn, fp, fn, tp = total_cm.ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        f1_scores.append(f1)

    # Build the DataFrame
    metrics_df = pd.DataFrame({
        'Model': list(models.keys()),
        'Mean Accuracy': mean_accuracies,
        'F1-Score': f1_scores
    })
    
    # Melt the dataframe for Seaborn plotting
    metrics_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.barplot(data=metrics_melted, x='Model', y='Score', hue='Metric', palette='viridis')
    plt.ylim(0, 1.05) 
    plt.title('Baseline Model Performance Comparison')
    plt.ylabel('Score')
    plt.legend(loc='upper left') 
    plt.show()


def plot_confusion_matrices(results, models):
    fig, axes = plt.subplots(1, len(models), figsize=(18, 5))
    
    for ax, name in zip(axes, models.keys()):
        cm = results[name]["cm"]
        sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', ax=ax,
                    xticklabels=['Control', 'Pathological'],
                    yticklabels=['Control', 'Pathological'])
        ax.set_title(f'{name} Confusion Matrix')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
    plt.tight_layout()
    plt.show()