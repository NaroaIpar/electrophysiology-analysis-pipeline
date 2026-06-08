import pandas as pd
import os
import numpy as np
import warnings
from scipy.stats import linregress


def _validate_input_df(df):
    if df is None:
        raise ValueError("❌ Error: Input dataset is None. Check that data was loaded correctly.")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"❌ Error: Expected a DataFrame, got {type(df).__name__}.")
    if len(df) == 0:
        raise ValueError("❌ Error: Dataset is empty (0 rows). Cannot process.")
    required_cols = ['Cell_ID', 'Target', 'Phenotype']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"❌ Error: Required columns {missing} not found in the dataset. "
            "Ensure the dataset was prepared correctly — run '00_create_datasets.ipynb' first."
        )


def get_custom_stats(row, cols, prefix, stats_list):
    values = row[cols].dropna().values.astype(float)

    if len(values) == 0:
        warnings.warn(
            f"⚠️ Warning: No valid data for feature group '{prefix}' in this cell — all sweep values are NaN. Setting to missing.",
            UserWarning, stacklevel=2
        )
        res_empty = {}
        for s in stats_list:
            if s == 'moving_avg':
                res_empty[f"{prefix}_{s}_mean"] = np.nan # Match the math key exactly
            else:
                res_empty[f"{prefix}_{s}"] = np.nan
        return pd.Series(res_empty)

    # if len(values) == 0: 
    #     return pd.Series({f"{prefix}_{s}": np.nan for s in stats_list})
    
    res = {}
    if 'mean' in stats_list:   res[f'{prefix}_mean'] = np.mean(values)
    if 'median' in stats_list: res[f'{prefix}_median'] = np.median(values)
    if 'min' in stats_list:    res[f'{prefix}_min'] = np.min(values)
    if 'max' in stats_list:    res[f'{prefix}_max'] = np.max(values)
    if 'std' in stats_list:    res[f'{prefix}_std'] = np.std(values)
    if 'q1' in stats_list:     res[f'{prefix}_q1'] = np.percentile(values, 25)
    if 'q3' in stats_list:     res[f'{prefix}_q3'] = np.percentile(values, 75)
    
    if 'slope' in stats_list:
        if len(values) > 1:
            m, _ = linregress(np.arange(len(values)), values)[:2]
            res[f'{prefix}_slope'] = m
        else:
            res[f'{prefix}_slope'] = 0.0
    
    if 'moving_avg' in stats_list:
        res[f'{prefix}_moving_avg_mean'] = np.mean(np.convolve(values, np.ones(3)/3, mode='valid')) if len(values) >= 3 else np.mean(values)
            
    return pd.Series(res)


def prepare_data_for_ml(df,
                                      fill_fr_with_zeros=True,
                                      preserve_max_common_sweeps=True,
                                      engineered_stats=['mean', 'median', 'std', 'slope', 'q1', 'q3', 'max', 'min'],
                                      column_fill_threshold=0.75):
    """
    Core biological cleaning logic. Takes a raw DataFrame and returns a fully
    imputed DataFrame in biological units, ready for Machine Learning.
    Scaling is intentionally omitted — it must happen inside the CV pipeline
    (fitted on training folds only) to avoid data leakage.
    """
    print("--- Starting Data Processing ---")
    _validate_input_df(df)
    df = df.copy()

    # 1. Basic Cleanup
    df.columns = df.columns.str.strip()
    df = df.replace(r'^\s*$', np.nan, regex=True)
    df['Phenotype'] = df['Phenotype'].astype(str).str.strip()

    # Define feature categories
    tabular_features = [
        'RMP_mean', 'R_in_mean', 'C_in_mean', 'EPSC_freq', 'EPSC_amp_mean',
        'IPSC_freq', 'IPSC_amp_mean', 'Rheobase_xfactor', 'AP_Threshold',
        'Membrane_Depol', 'AP_Amplitude', 'AP_AHP', 'AP_HalfWidth'
    ]
    fr_cols = [c for c in df.columns if c.startswith('FR_Sweep')]
    k_cols = [c for c in df.columns if c.startswith('K_Sweep')]
    ih_cols = [c for c in df.columns if c.startswith('Ih_Sweep')]
    na_cols = [c for c in df.columns if c.startswith('Na_Sweep')]
    all_potential_features = tabular_features + fr_cols + k_cols + ih_cols + na_cols

    # 2. THE ZERO-INFORMATION FILTER
    feature_mask = df[all_potential_features].isnull().all(axis=1)
    dropped_cells_list = df.loc[feature_mask, 'Cell_ID'].tolist()

    if len(dropped_cells_list) > 0:
        print(f"CRITICAL CLEANUP: Dropped {len(dropped_cells_list)} 'Ghost Cells'. IDs: {dropped_cells_list}")

    df = df.dropna(subset=all_potential_features, how='all')

    if len(df) == 0:
        raise ValueError(
            "❌ Error: All rows were removed as 'Ghost Cells' (no feature data at all). "
            "The dataset may be empty or incorrectly formatted."
        )

    # 3. Tabular Filter
    valid_tabular = []
    for col in tabular_features:
        fill_rate = df[col].count() / len(df)
        if fill_rate >= column_fill_threshold:
            valid_tabular.append(col)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 4. Firing Rate Logic (Treating silence as 0 Hz)
    if fill_fr_with_zeros:
        for col in fr_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # 5. Maximum Common Sweeps (Fixed)
    current_types = {'FR': fr_cols, 'K': k_cols, 'Na': na_cols, 'Ih': ih_cols}
    common_sweep_cols = []
    all_stat_dfs = []
    
    if preserve_max_common_sweeps:
        for pfx, cols in current_types.items():
            # NEW LOGIC: Keep the column if it meets the fill threshold (e.g., 75% full)
            # instead of requiring it to be 100% full.
            max_common = [c for c in cols if (df[c].count() / len(df)) >= column_fill_threshold]
            common_sweep_cols.extend(max_common)

    # 6. Feature Engineering
    else: 
        for pfx, cols in current_types.items():
            # (Note: I changed the list comprehension here so it appends correctly per prefix)
            stat_df = df.apply(lambda r: get_custom_stats(r, cols, pfx, engineered_stats), axis=1)
            all_stat_dfs.append(stat_df)
    
    final_df = pd.concat([df[['Cell_ID', 'Target', 'Phenotype'] + valid_tabular + common_sweep_cols]] + all_stat_dfs, axis=1)
    
    # 7. Final Imputation with Safety Fallbacks
    numeric_final = final_df.select_dtypes(include=[np.number]).columns
    imputed_cols = []
    for col in numeric_final:
        if col == 'Target': continue # NEVER impute the target label!

        n_missing = final_df[col].isnull().sum()
        final_df[col] = final_df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

        # Fallbacks for empty groups
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(final_df[col].median())
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(0)

        if n_missing > 0:
            imputed_cols.append(f"  ℹ️  '{col}': {n_missing} missing value(s) filled using group medians")

    if imputed_cols:
        print("Imputation summary:")
        for line in imputed_cols:
            print(line)

    print(f"✅ Processing and Imputation complete. Final shape: {final_df.shape}")
    return final_df



def impute_features(df,
                    fill_fr_with_zeros=True,
                    preserve_max_common_sweeps=True,
                    engineered_stats=['mean', 'median', 'std', 'slope', 'q1', 'q3', 'max', 'min'],
                    column_fill_threshold=0.75):
    """
    Cleans and imputes missing values in the raw dataset.
    RETURNS BIOLOGICAL UNITS (NO SCALING APPLIED). Perfect for EDA and Stats.
    """
    print("--- Starting Data Cleaning & Imputation ---")
    _validate_input_df(df)
    df = df.copy() # Prevents SettingWithCopy warnings

    # 1. Basic Cleanup
    df.columns = df.columns.str.strip()
    df = df.replace(r'^\s*$', np.nan, regex=True)
    df['Phenotype'] = df['Phenotype'].astype(str).str.strip()

    # Define feature categories
    tabular_features = [
        'RMP_mean', 'R_in_mean', 'C_in_mean', 'EPSC_freq', 'EPSC_amp_mean',
        'IPSC_freq', 'IPSC_amp_mean', 'Rheobase_xfactor', 'AP_Threshold',
        'Membrane_Depol', 'AP_Amplitude', 'AP_AHP', 'AP_HalfWidth'
    ]
    fr_cols = [c for c in df.columns if c.startswith('FR_Sweep')]
    k_cols = [c for c in df.columns if c.startswith('K_Sweep')]
    ih_cols = [c for c in df.columns if c.startswith('Ih_Sweep')]
    na_cols = [c for c in df.columns if c.startswith('Na_Sweep')]
    all_potential_features = tabular_features + fr_cols + k_cols + ih_cols + na_cols

    # 2. THE ZERO-INFORMATION FILTER
    feature_mask = df[all_potential_features].isnull().all(axis=1)
    dropped_cells_list = df.loc[feature_mask, 'Cell_ID'].tolist()

    if len(dropped_cells_list) > 0:
        print(f"CRITICAL CLEANUP: Dropped {len(dropped_cells_list)} 'Ghost Cells'. IDs: {dropped_cells_list}")

    df = df.dropna(subset=all_potential_features, how='all')

    if len(df) == 0:
        raise ValueError(
            "❌ Error: All rows were removed as 'Ghost Cells' (no feature data at all). "
            "The dataset may be empty or incorrectly formatted."
        )

    # 3. Tabular Filter (The "Veridico" Check)
    valid_tabular = []
    for col in tabular_features:
        fill_rate = df[col].count() / len(df)
        if fill_rate >= column_fill_threshold:
            valid_tabular.append(col)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

    # 4. Firing Rate Logic (Treating silence as 0 Hz)
    if fill_fr_with_zeros:
        for col in fr_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # 5. Maximum Common Sweeps
    current_types = {'FR': fr_cols, 'K': k_cols, 'Na': na_cols, 'Ih': ih_cols}
    common_sweep_cols = []
    if preserve_max_common_sweeps:
        for pfx, cols in current_types.items():
            max_common = [c for c in cols if df[c].notnull().all()]
            common_sweep_cols.extend(max_common)

    # 6. Feature Engineering
    # (Make sure your get_custom_stats function is defined above this cell)
    all_stat_dfs = [df.apply(lambda r: get_custom_stats(r, cols, pfx, engineered_stats), axis=1) for pfx, cols in current_types.items()]
    final_df = pd.concat([df[['Cell_ID', 'Target', 'Phenotype'] + valid_tabular + common_sweep_cols]] + all_stat_dfs, axis=1)
    
    # 7. Final Imputation with Safety Fallbacks
    numeric_final = final_df.select_dtypes(include=[np.number]).columns
    imputed_cols = []
    for col in numeric_final:
        if col == 'Target': continue # Don't impute the target label!

        n_missing = final_df[col].isnull().sum()
        # A: Try group median
        final_df[col] = final_df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

        # B: Fallback to global median if an entire group was empty
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(final_df[col].median())

        # C: Fallback to 0 if the entire column was empty
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(0)

        if n_missing > 0:
            imputed_cols.append(f"  ℹ️  '{col}': {n_missing} missing value(s) filled using group medians")

    if imputed_cols:
        print("Imputation summary:")
        for line in imputed_cols:
            print(line)

    print(f"✅ Imputation complete. Final shape: {final_df.shape}")
    return final_df


def _select_and_fill_sweeps(df, current_types, sweep_strategy, almost_max_percentile, fill_fr_with_zeros):
    """
    Selects sweep columns and fills missing values according to the chosen strategy.

    Sweep count selection:
        'median_*'      -> keep the median number of sweeps across all cells
        'almost_max_*'  -> keep the `almost_max_percentile`-th percentile of sweep counts

    Fill strategy for missing values in selected columns:
        '*_neutral'     -> FR: 0  |  Na / K / Ih: column median
                          (FR silence is biologically 0; the other currents have no
                           natural resting zero, so their population median is used)
        '*_col_median'  -> column median for every current type (including FR)

    Returns a list of selected column names; `df` is modified in-place.
    """
    selected_cols = []

    for pfx, cols in current_types.items():
        if not cols:
            continue

        for c in cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')

        # Count non-null sweeps per cell for this current type
        sweep_counts = df[cols].notnull().sum(axis=1)

        if sweep_strategy.startswith('median'):
            n_keep = int(round(np.median(sweep_counts)))
        else:  # almost_max
            n_keep = int(round(np.percentile(sweep_counts, almost_max_percentile)))

        n_keep = max(1, min(n_keep, len(cols)))  # clamp to [1, n_cols]

        # Pick the n_keep most-populated columns
        fill_rates = df[cols].notnull().sum() / len(df)
        sorted_cols = fill_rates.sort_values(ascending=False).index.tolist()
        keep_cols = sorted_cols[:n_keep]

        use_neutral = sweep_strategy.endswith('neutral')

        for c in keep_cols:
            if df[c].isnull().any():
                if use_neutral and pfx == 'FR' and fill_fr_with_zeros:
                    fill_val = 0.0          # biological silence = 0 Hz
                else:
                    fill_val = df[c].median()  # col median for Na/K/Ih neutral, or all col_median cases

                df[c] = df[c].fillna(fill_val)

        selected_cols.extend(keep_cols)

    return selected_cols


def impute_features_with_sweep_strategy(
    df,
    sweep_strategy='median_neutral',
    almost_max_percentile=90,
    fill_fr_with_zeros=True,
    engineered_stats=None,
    column_fill_threshold=0.75,
    use_feature_engineering=False,
):
    """
    Cleans and imputes the dataset with flexible sweep-count strategies.
    Returns biological units (no scaling applied) — suitable for EDA and ML.

    Parameters
    ----------
    sweep_strategy : str
        How to decide how many sweeps to keep and how to fill missing values.

        'median_neutral'
            Keep the median number of sweeps (across all cells) for each
            current type.  Missing slots are filled with the *neutral* value:
            0 for FR (silence = no firing), column median for Na / K / Ih
            (these currents have no natural resting zero).

        'median_col_median'
            Same sweep-count selection as above, but ALL missing slots are
            filled with the column-wise median, including FR.

        'almost_max_neutral'
            Keep up to the `almost_max_percentile`-th percentile of sweep
            counts (default: 90th → most cells have that many sweeps). Missing
            slots are filled with the neutral value (0 for FR, col median for
            Na / K / Ih).

        'almost_max_col_median'
            Same sweep-count selection as above, but ALL missing slots are
            filled with the column-wise median.

    almost_max_percentile : int, default 90
        Percentile used for the 'almost_max_*' strategies.  90 means "keep as
        many sweeps as 90 % of cells actually recorded".

    fill_fr_with_zeros : bool, default True
        Pre-fills *all* FR NaNs with 0 before the sweep strategy runs (a cell
        that didn't fire at all still has a valid 0 Hz reading).  Only relevant
        when the strategy uses the neutral fill for FR.

    use_feature_engineering : bool, default False
        If True, also appends per-cell summary statistics (mean, std, slope …)
        for each current type via `get_custom_stats`.

    engineered_stats : list or None
        Stats to compute when use_feature_engineering=True.

    column_fill_threshold : float, default 0.75
        Minimum fill-rate required to keep a tabular feature column.
    """
    if engineered_stats is None:
        engineered_stats = ['mean', 'median', 'std', 'slope', 'q1', 'q3', 'max', 'min']

    valid_strategies = {'median_neutral', 'median_col_median',
                        'almost_max_neutral', 'almost_max_col_median'}
    if sweep_strategy not in valid_strategies:
        raise ValueError(
            f"❌ Error: Unknown sweep_strategy '{sweep_strategy}'. "
            f"Choose one of: {sorted(valid_strategies)}"
        )

    print(f"--- Starting Data Cleaning & Imputation [strategy={sweep_strategy}] ---")
    _validate_input_df(df)
    df = df.copy()

    # 1. Basic cleanup
    df.columns = df.columns.str.strip()
    df = df.replace(r'^\s*$', np.nan, regex=True)
    df['Phenotype'] = df['Phenotype'].astype(str).str.strip()

    tabular_features = [
        'RMP_mean', 'R_in_mean', 'C_in_mean', 'EPSC_freq', 'EPSC_amp_mean',
        'IPSC_freq', 'IPSC_amp_mean', 'Rheobase_xfactor', 'AP_Threshold',
        'Membrane_Depol', 'AP_Amplitude', 'AP_AHP', 'AP_HalfWidth'
    ]
    fr_cols  = [c for c in df.columns if c.startswith('FR_Sweep')]
    k_cols   = [c for c in df.columns if c.startswith('K_Sweep')]
    ih_cols  = [c for c in df.columns if c.startswith('Ih_Sweep')]
    na_cols  = [c for c in df.columns if c.startswith('Na_Sweep')]
    all_potential_features = tabular_features + fr_cols + k_cols + ih_cols + na_cols

    # 2. Drop ghost cells (no feature data at all)
    feature_mask = df[all_potential_features].isnull().all(axis=1)
    dropped = df.loc[feature_mask, 'Cell_ID'].tolist()
    if dropped:
        print(f"CRITICAL CLEANUP: Dropped {len(dropped)} 'Ghost Cells'. IDs: {dropped}")
    df = df.dropna(subset=all_potential_features, how='all')

    if len(df) == 0:
        raise ValueError(
            "❌ Error: All rows were removed as 'Ghost Cells' (no feature data at all). "
            "The dataset may be empty or incorrectly formatted."
        )

    # 3. Tabular features — keep columns above fill threshold, impute by group median
    valid_tabular = []
    for col in tabular_features:
        if df[col].count() / len(df) >= column_fill_threshold:
            valid_tabular.append(col)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

    # 4. Pre-fill FR with zeros (silence = 0 Hz) before strategy runs
    if fill_fr_with_zeros:
        for col in fr_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # 5. Sweep selection + fill according to chosen strategy
    current_types = {'FR': fr_cols, 'K': k_cols, 'Na': na_cols, 'Ih': ih_cols}
    sweep_cols = _select_and_fill_sweeps(
        df, current_types, sweep_strategy, almost_max_percentile, fill_fr_with_zeros
    )

    # Report selection
    for pfx, cols in current_types.items():
        kept = [c for c in sweep_cols if c.startswith(pfx)]
        print(f"  {pfx}: kept {len(kept)} / {len(cols)} sweep columns "
              f"(strategy={sweep_strategy})")

    # 6. Optional feature engineering (summary stats per current type)
    all_stat_dfs = []
    if use_feature_engineering:
        all_stat_dfs = [
            df.apply(lambda r: get_custom_stats(r, cols, pfx, engineered_stats), axis=1)
            for pfx, cols in current_types.items()
        ]

    final_df = pd.concat(
        [df[['Cell_ID', 'Target', 'Phenotype'] + valid_tabular + sweep_cols]] + all_stat_dfs,
        axis=1
    )

    # 7. Final imputation safety pass (group median → global median → 0)
    numeric_cols = final_df.select_dtypes(include=[np.number]).columns
    imputed_cols = []
    for col in numeric_cols:
        if col == 'Target':
            continue
        n_missing = final_df[col].isnull().sum()
        final_df[col] = final_df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(final_df[col].median())
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(0)
        if n_missing > 0:
            imputed_cols.append(f"  ℹ️  '{col}': {n_missing} missing value(s) filled using group medians")

    if imputed_cols:
        print("Imputation summary:")
        for line in imputed_cols:
            print(line)

    print(f"✅ Imputation complete. Final shape: {final_df.shape}")
    return final_df


def prepare_data_for_eda(df,
                            fill_fr_with_zeros=True,
                            preserve_max_common_sweeps=True,
                            engineered_stats=['mean', 'median', 'std', 'slope', 'q1', 'q3', 'max', 'min'],
                            column_fill_threshold=0.75):
    """
    Cleans and imputes missing values in the raw dataset.
    RETURNS BIOLOGICAL UNITS (NO SCALING APPLIED). Perfect for EDA and Stats.
    """
    print("--- Starting Data Cleaning & Imputation ---")
    _validate_input_df(df)
    df = df.copy() # Prevents SettingWithCopy warnings

    # 1. Basic Cleanup
    df.columns = df.columns.str.strip()
    df = df.replace(r'^\s*$', np.nan, regex=True)
    df['Phenotype'] = df['Phenotype'].astype(str).str.strip()

    # Define feature categories
    tabular_features = [
        'RMP_mean', 'R_in_mean', 'C_in_mean', 'EPSC_freq', 'EPSC_amp_mean',
        'IPSC_freq', 'IPSC_amp_mean', 'Rheobase_xfactor', 'AP_Threshold',
        'Membrane_Depol', 'AP_Amplitude', 'AP_AHP', 'AP_HalfWidth'
    ]
    fr_cols = [c for c in df.columns if c.startswith('FR_Sweep')]
    k_cols = [c for c in df.columns if c.startswith('K_Sweep')]
    ih_cols = [c for c in df.columns if c.startswith('Ih_Sweep')]
    na_cols = [c for c in df.columns if c.startswith('Na_Sweep')]
    all_potential_features = tabular_features + fr_cols + k_cols + ih_cols + na_cols

    # 2. THE ZERO-INFORMATION FILTER
    feature_mask = df[all_potential_features].isnull().all(axis=1)
    dropped_cells_list = df.loc[feature_mask, 'Cell_ID'].tolist()

    if len(dropped_cells_list) > 0:
        print(f"CRITICAL CLEANUP: Dropped {len(dropped_cells_list)} 'Ghost Cells'. IDs: {dropped_cells_list}")

    df = df.dropna(subset=all_potential_features, how='all')

    if len(df) == 0:
        raise ValueError(
            "❌ Error: All rows were removed as 'Ghost Cells' (no feature data at all). "
            "The dataset may be empty or incorrectly formatted."
        )

    # 3. Tabular Filter (The "Veridico" Check)
    valid_tabular = []
    for col in tabular_features:
        fill_rate = df[col].count() / len(df)
        if fill_rate >= column_fill_threshold:
            valid_tabular.append(col)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

    # 4. Firing Rate Logic (Treating silence as 0 Hz)
    if fill_fr_with_zeros:
        for col in fr_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # 5. Maximum Common Sweeps (RELAXED FOR IMPUTATION)
    current_types = {'FR': fr_cols, 'K': k_cols, 'Na': na_cols, 'Ih': ih_cols}
    common_sweep_cols = []
    all_stat_dfs = []
    if preserve_max_common_sweeps:
        for pfx, cols in current_types.items():
            for c in cols:
                # Force to numeric first so we can count real values safely
                df[c] = pd.to_numeric(df[c], errors='coerce')

                # Only keep the sweep if it passes the threshold (e.g., 75% of mice have it)
                fill_rate = df[c].count() / len(df)
                if fill_rate >= column_fill_threshold:
                    common_sweep_cols.append(c)
    else:
        # 6. Feature Engineering
        # (Make sure your get_custom_stats function is defined above this cell)
        for pfx, cols in current_types.items():
            for c in cols:
                all_stat_dfs = [df.apply(lambda r: get_custom_stats(r, cols, pfx, engineered_stats), axis=1) for pfx, cols in current_types.items()]
    
    final_df = pd.concat([df[['Cell_ID', 'Target', 'Phenotype'] + valid_tabular + common_sweep_cols]] + all_stat_dfs, axis=1)
        
    # 7. Final Imputation with Safety Fallbacks
    numeric_final = final_df.select_dtypes(include=[np.number]).columns
    imputed_cols = []
    for col in numeric_final:
        if col == 'Target': continue # Don't impute the target label!

        n_missing = final_df[col].isnull().sum()
        # A: Try group median
        final_df[col] = final_df.groupby('Phenotype')[col].transform(lambda x: x.fillna(x.median()))

        # B: Fallback to global median if an entire group was empty
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(final_df[col].median())

        # C: Fallback to 0 if the entire column was empty
        if final_df[col].isnull().any():
            final_df[col] = final_df[col].fillna(0)

        if n_missing > 0:
            imputed_cols.append(f"  ℹ️  '{col}': {n_missing} missing value(s) filled using group medians")

    if imputed_cols:
        print("Imputation summary:")
        for line in imputed_cols:
            print(line)

    print(f"✅ Imputation complete. Final shape: {final_df.shape}")
    return final_df


