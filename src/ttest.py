"""
NeuroThesis Pipeline - Statistical Profiling and Hypothesis Testing
Author: Naroa Iparraguirre Villar
Description: Statistical testing for biological phenotype comparisons (Student's/Welch's T-test,
             FDR correction) and unsupervised cluster profiling (Welch's T-test / ANOVA).
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display


# ==========================================
# 0. HELPER FUNCTIONS
# ==========================================

def remove_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return series[(series >= Q1 - 1.5 * IQR) & (series <= Q3 + 1.5 * IQR)]


def _format_p(p_val):
    if p_val < 0.001:
        return "< 0.001 ***"
    elif p_val < 0.01:
        return f"{p_val:.3f} **"
    elif p_val < 0.05:
        return f"{p_val:.3f} *"
    else:
        return f"{p_val:.3f} (ns)"


# ==========================================
# 1. BIOLOGICAL LABEL STATISTICS
# ==========================================

def calculate_univariate_statistics(df, feature_cols, target_col='Phenotype', g1='Control', g2='Pathological', remove_outliers=True, alpha=0.05):
    """
    Student's T-test (equal variance) on Control vs. Pathological.
    Returns raw p-values only — apply apply_fdr_correction() separately.
    """
    results = []
    data_g1 = df[df[target_col] == g1]
    data_g2 = df[df[target_col] == g2]

    for feature in feature_cols:
        v1 = data_g1[feature].dropna()
        v2 = data_g2[feature].dropna()

        if remove_outliers:
            v1 = remove_outliers_iqr(v1)
            v2 = remove_outliers_iqr(v2)

        if len(v1) < 3 or len(v2) < 3:
            continue

        stat, p_val = stats.ttest_ind(v1, v2, equal_var=True)

        results.append({
            'Feature': feature,
            'Control_Mean': v1.mean(),
            'Pathological_Mean': v2.mean(),
            'Fold_Change': v2.mean() / v1.mean() if v1.mean() != 0 else 0,
            'Raw_p_value': p_val,
        })

    res_df = pd.DataFrame(results).dropna()
    res_df['Significant'] = res_df['Raw_p_value'] < alpha
    cols = ['Feature', 'Control_Mean', 'Pathological_Mean', 'Fold_Change', 'Raw_p_value', 'Significant']
    return res_df[cols].sort_values('Raw_p_value').reset_index(drop=True)


def apply_fdr_correction(stats_df, alpha=0.05):
    """
    Applies Benjamini-Hochberg FDR correction to raw p-values from calculate_univariate_statistics().
    """
    significant, fdr_p_vals, _, _ = multipletests(
        stats_df['Raw_p_value'], alpha=alpha, method='fdr_bh'
    )
    res_df = stats_df.copy()
    res_df['FDR_p_value'] = fdr_p_vals
    res_df['Significant'] = significant
    cols = ['Feature', 'Control_Mean', 'Pathological_Mean', 'Fold_Change', 'Raw_p_value', 'FDR_p_value', 'Significant']
    return res_df[cols].sort_values('FDR_p_value').reset_index(drop=True)


def calculate_phenotype_statistics(df, feature_cols, target_col='Phenotype', g1='Control', g2='Pathological', remove_outliers=True):
    """
    Student's T-test (equal variance) + Benjamini-Hochberg FDR in one step.
    Convenience wrapper combining calculate_univariate_statistics and apply_fdr_correction.
    """
    results = []
    data_g1 = df[df[target_col] == g1]
    data_g2 = df[df[target_col] == g2]

    for feature in feature_cols:
        v1 = data_g1[feature].dropna()
        v2 = data_g2[feature].dropna()

        if remove_outliers:
            v1 = remove_outliers_iqr(v1)
            v2 = remove_outliers_iqr(v2)

        if len(v1) < 3 or len(v2) < 3:
            continue

        stat, p_val = stats.ttest_ind(v1, v2, equal_var=True)
        mean_g1 = v1.mean()
        mean_g2 = v2.mean()

        results.append({
            'Feature': feature,
            'Control_Mean': mean_g1,
            'Pathological_Mean': mean_g2,
            'Fold_Change': mean_g2 / mean_g1 if mean_g1 != 0 else 0,
            'Raw_p_value': p_val,
        })

    res_df = pd.DataFrame(results).dropna()
    res_df['Significant'], res_df['FDR_p_value'], _, _ = multipletests(
        res_df['Raw_p_value'], alpha=0.05, method='fdr_bh'
    )
    return res_df.sort_values('FDR_p_value').reset_index(drop=True)


def profile_biological_labels_with_stats(df, feature_cols, target_col='Phenotype', g1='Control', g2='Pathological', remove_outliers=True):
    """
    Welch's T-test (unequal variance) comparing Control vs. Pathological on biological labels.
    Use this in the EDA notebook (section 5.5) to contrast with the equal-variance Student's
    result from calculate_univariate_statistics — differences between the two reveal whether
    the homoscedasticity assumption was distorting significance.

    Returns a summary DataFrame with group means and annotated p-values.
    """
    print(f"--- Welch's T-Test: {g1} vs. {g2} (biological labels) ---")

    data_g1 = df[df[target_col] == g1]
    data_g2 = df[df[target_col] == g2]

    rows = []
    for feature in feature_cols:
        v1 = data_g1[feature].dropna()
        v2 = data_g2[feature].dropna()

        if remove_outliers:
            v1 = remove_outliers_iqr(v1)
            v2 = remove_outliers_iqr(v2)

        if len(v1) < 3 or len(v2) < 3:
            continue

        stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)  # Welch's

        rows.append({
            'Feature':             feature,
            f'{g1}_Mean':          round(v1.mean(), 3),
            f'{g2}_Mean':          round(v2.mean(), 3),
            'p-value (Welch)':     _format_p(p_val),
            'Raw_p_value':         p_val,
        })

    res_df = pd.DataFrame(rows).sort_values('Raw_p_value').reset_index(drop=True)
    res_df['Significant'] = res_df['Raw_p_value'] < 0.05

    print(res_df[['Feature', f'{g1}_Mean', f'{g2}_Mean', 'p-value (Welch)', 'Significant']].to_string(index=False))
    print("-" * 60)
    print(f"Nominally significant features (p < 0.05, uncorrected): {res_df['Significant'].sum()}")
    return res_df


# ==========================================
# 2. UNSUPERVISED CLUSTER PROFILING
# ==========================================

def profile_clusters_with_stats(df, feature_cols, cluster_col='Cluster_Label', plot_it=False, save_it=False):
    """
    Welch's T-test (k=2) or one-way ANOVA (k>2) across unsupervised cluster labels.
    Use this in the clustering notebook (03), NOT in the EDA notebook.

    Parameters
    ----------
    cluster_col : str
        Column containing cluster assignments (e.g. 'Cluster_Label' from K-Means).
    """
    print("--- Unsupervised Cluster Profiling with Statistics ---")

    clusters = sorted(df[cluster_col].dropna().unique())
    k = len(clusters)

    cluster_means = df.groupby(cluster_col)[feature_cols].mean().T.round(3)
    p_strings = {}

    for feature in feature_cols:
        groups = [df[df[cluster_col] == c][feature].dropna() for c in clusters]

        if k == 2:
            stat, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            test_name = "Welch's T-test"
        elif k > 2:
            stat, p_val = stats.f_oneway(*groups)
            test_name = "ANOVA"
        else:
            p_val = 1.0
            test_name = "N/A"

        p_strings[feature] = _format_p(p_val)

    cluster_means['p-value'] = pd.Series(p_strings)

    print("\nAverage Values per Cluster:")
    print(cluster_means.to_string())
    print("-" * 50)

    if plot_it or save_it:
        for feature in feature_cols:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.boxplot(data=df, x=cluster_col, y=feature,
                        hue=cluster_col, palette='pastel', legend=False, ax=ax)
            sns.swarmplot(data=df, x=cluster_col, y=feature,
                          color='black', alpha=0.6, size=5, ax=ax)
            ax.set_title(f'{feature} by Cluster\n{test_name}: {p_strings[feature]}',
                         fontsize=14, fontweight='bold')
            ax.set_xlabel('Unsupervised Cluster', fontsize=12)
            ax.set_ylabel(feature, fontsize=12)
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            if plot_it:
                plt.show()
            else:
                plt.close(fig)

    return cluster_means


# ==========================================
# 3. SWEEP CURVES (Two-Way ANOVA)
# ==========================================

def analyze_sweeps_two_way_anova(df, sweep_prefix):
    """
    Two-Way ANOVA on dynamic sweep protocols.
    Tests for effects of Phenotype, Sweep_Step, and their interaction.
    """
    sweep_cols = [c for c in df.columns if c.startswith(sweep_prefix)]
    if not sweep_cols:
        return None

    df_melt = df[['Cell_ID', 'Phenotype'] + sweep_cols].melt(
        id_vars=['Cell_ID', 'Phenotype'],
        value_vars=sweep_cols,
        var_name='Sweep_Step',
        value_name='Measurement',
    ).dropna(subset=['Measurement'])

    model = ols('Measurement ~ C(Phenotype) + C(Sweep_Step) + C(Phenotype):C(Sweep_Step)', data=df_melt).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    anova_table['Significant'] = anova_table['PR(>F)'] < 0.05
    return anova_table
