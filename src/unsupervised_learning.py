# src/unsupervised_learning.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import umap
import math

from scipy import stats

from statsmodels.stats.multitest import multipletests # Required for FDR correction

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_selection import mutual_info_classif

import config

from src.data_io import save_stats_plot_in_outputs, save_clustering_plot_in_outputs



# 1. CARGA Y LIMPIEZA
def prepare_unsupervised_features(df):
    """
    Prepares a clean dataframe for distance-based ML algorithms.
    Maps target labels, isolates numerical features, and applies Z-score scaling.
    """
    # Create a copy to avoid SettingWithCopy warnings
    df_processed = df.copy()
    
    # Mapeo de Target para visualización
    df_processed['Condition'] = df_processed['Target'].map({0: 'Control', 1: 'Pathological'})
    
    # Separamos features numéricas de los metadatos
    metadata_cols = ['Cell_ID', 'Phenotype', 'Target', 'Condition']
    features = df_processed.drop(columns=metadata_cols, errors='ignore')
    target = df_processed['Condition']
    
    # Imputación de seguridad (por si algún NaN sobrevivió a la etapa anterior)
    imputer = SimpleImputer(keep_empty_features=True)
    X_imputed = imputer.fit_transform(features)
    
    # Escalado Z-score (Crucial para PCA y K-Means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    return X_scaled, target, features.columns, df_processed



def run_dimension_reduction(X_scaled, target, method='pca', n_dims=2):
    """
    Ejecuta el modelo seleccionado (pca, tsne, umap) para n dimensiones.
    Devuelve un DataFrame estandarizado y el modelo.
    """
    valid_methods = ['pca', 'tsne', 'umap']
    if method.lower() not in valid_methods:
        raise ValueError(
            f"❌ Error: Unknown dimensionality reduction method '{method}'. "
            f"Choose from: {valid_methods}"
        )

    if X_scaled is None or len(X_scaled) == 0:
        raise ValueError(
            "❌ Error: Input data is empty or None. Cannot run dimensionality reduction. "
            "Check that data was loaded and imputed correctly."
        )

    n_samples, n_features = X_scaled.shape

    if np.isnan(X_scaled).any():
        raise ValueError(
            "❌ Error: Input data still contains NaN values. "
            "Run imputation first (e.g. clean_and_impute.py) before dimensionality reduction."
        )

    max_dims = min(n_samples, n_features) - 1
    if n_dims < 1 or n_dims > max_dims:
        raise ValueError(
            f"❌ Error: Cannot reduce to {n_dims} dimensions from a dataset with "
            f"{n_samples} samples and {n_features} features. "
            f"n_dims must be between 1 and {max_dims}."
        )

    # 1. Detección de Outliers (Común para todos)
    iso = IsolationForest(contamination=config.CLUST_SETTINGS["outlier_contamination_rate"], random_state=config.ML_SETTINGS["random_state"])
    outliers = iso.fit_predict(X_scaled)
    
    # 2. Selección de Modelo
    if method.lower() == 'pca':
        model = PCA(
            n_components=n_dims, 
            random_state=config.ML_SETTINGS["random_state"]
        )
        
    elif method.lower() == 'tsne':
        model = TSNE(
            n_components=n_dims, 
            perplexity=config.CLUST_SETTINGS["tsne_perplexity"], 
            random_state=config.ML_SETTINGS["random_state"], 
            init='pca', 
            learning_rate='auto'
        )
        
    elif method.lower() == 'umap':
        model = umap.UMAP(
            n_components=n_dims, 
            n_neighbors=config.CLUST_SETTINGS["umap_n_neighbors"], 
            min_dist=config.CLUST_SETTINGS["umap_min_dist"], 
            random_state=config.ML_SETTINGS["random_state"]
        )
        
    else:
        raise ValueError(f"❌ Error: Unknown method '{method}'. Choose from: {valid_methods}")

    # 3. Fit & Transform
    results = model.fit_transform(X_scaled)
    
    # 4. Crear DataFrame estándar
    cols = [f'Comp{i+1}' for i in range(n_dims)]
    df_res = pd.DataFrame(results, columns=cols)
    df_res['Condition'] = target.values
    df_res['Type'] = np.where(outliers == -1, 'Outlier', 'Normal')
    
    return df_res, model


def plot_2d_general(df_res, method_name, model=None, save_it=False, output_dir="outputs/Figures/Clustering"):
    """Plot 2D para cualquier modelo con mapeo y colores estrictos."""
    df_plot = df_res.copy()
    
    # 1. Map dataset-specific columns to the required names
    rename_map = {
        'Target': 'Condition',
        'Phenotype': 'Type'
    }
    df_plot = df_plot.rename(columns=rename_map)
    
    # 2. Map conditions to standard string format
    def map_condition(x):
        if x in [0, '0', '0.0', 'Control', False, 'control']:
            return 'Control'
        elif x in [1, '1', '1.0', 'Pathological', True, 'pathological']:
            return 'Pathological'
        return str(x)
        
    if 'Condition' in df_plot.columns:
        df_plot['Condition'] = df_plot['Condition'].apply(map_condition).astype(str)
        
    if 'Type' in df_plot.columns:
        df_plot['Type'] = df_plot['Type'].astype(str)
    else:
        df_plot['Type'] = 'Normal'

    print("--- Diagnóstico del DataFrame ---")
    print(df_plot[['Condition', 'Type']].value_counts())

    plt.figure(figsize=(12, 8))

    # Título dinámico
    title = f'Análisis {method_name.upper()} 2D'
    if method_name.lower() == 'pca' and model is not None:
        var = model.explained_variance_ratio_
        title += f' (Varianza Total: {np.sum(var)*100:.2f}%)'
        label_x, label_y = f'PC1 ({var[0]:.2%})', f'PC2 ({var[1]:.2%})'
    else:
        label_x, label_y = f'{method_name.upper()} 1', f'{method_name.upper()} 2'

    # 3. Explicit palette and markers 
    palette = {'Control': 'forestgreen', 'Pathological': 'crimson'}
    markers = {'Normal': 'o', 'Outlier': 'X'}
    hue_order = ['Control', 'Pathological']
    
    sns.scatterplot(
        x='Comp1', y='Comp2', 
        hue='Condition', 
        style='Type', 
        data=df_plot,
        hue_order=hue_order,
        palette=palette,
        markers=markers,
        s=100, alpha=0.7
    )

    plt.title(title, fontsize=15)
    plt.xlabel(label_x)
    plt.ylabel(label_y)
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig = plt.gcf()

    if save_it:
        from data_io import save_clustering_plot_in_outputs
        save_clustering_plot_in_outputs(fig, model_name=method_name, output_dir=output_dir)

    plt.show()
    return fig

def plot_3d_general(df_res, method_name, model=None, save_it=False, output_dir="outputs/Figures/Clustering"):
    """Plot 3D interactivo para cualquier modelo."""
    df_plot = df_res.copy()
    
    rename_map = {
        'Target': 'Condition',
        'Phenotype': 'Type'
    }
    df_plot = df_plot.rename(columns=rename_map)
    
    condition_mapping = {
        0: 'Control', 1: 'Pathological',
        '0': 'Control', '1': 'Pathological',
        'Control': 'Control', 'Pathological': 'Pathological',
        False: 'Control', True: 'Pathological'
    }
    if 'Condition' in df_plot.columns:
        df_plot['Condition'] = df_plot['Condition'].replace(condition_mapping)

    title = f"{method_name.upper()} Interactivo 3D"
    if method_name.lower() == 'pca' and model is not None:
        title += f" (Varianza: {np.sum(model.explained_variance_ratio_)*100:.2f}%)"

    fig = px.scatter_3d(
        df_plot, x='Comp1', y='Comp2', z='Comp3',
        color='Condition', symbol='Type' if 'Type' in df_plot.columns else None,
        color_discrete_map={
            'Control': config.COLORS["Control"], 
            'Pathological': config.COLORS["Pathological"]
        },
        symbol_map={'Normal': 'circle', 'Outlier': 'x'},
        title=title, opacity=0.7,
        labels={'Comp1': 'Eje 1', 'Comp2': 'Eje 2', 'Comp3': 'Eje 3'}
    )
    fig.update_traces(marker=dict(size=5))

    if save_it:
        os.makedirs(output_dir, exist_ok=True)
        filename = f"ClusterProfile_3D_{method_name}.html"
        fig.write_html(os.path.join(output_dir, filename))
        print(f"✅ 3D Interactive plot saved to: {os.path.join(output_dir, filename)}")

    fig.show()
    return fig


def loading_analysis_general(model, feature_names, method='pca', X_scaled=None, df_res=None):
    """
    Si es PCA, usa componentes. Si es t-SNE/UMAP, usa correlación Pearson.
    """
    if method.lower() == 'pca':
        loadings = pd.DataFrame(model.components_.T, columns=[f'PC{i+1}' for i in range(model.n_components)], index=feature_names)
    else:
        # --- NUEVA COMPROBACIÓN DE SEGURIDAD ---
        if X_scaled is None or df_res is None:
            print(f"❌ Error: Para {method} necesitas pasar 'X_scaled' y 'df_res' a la función.")
            return None
        
        # Pseudo-loadings mediante correlación
        correlations = []
        comp_cols = [c for c in df_res.columns if 'Comp' in c]
        for col in comp_cols:
            corr_dim = [np.corrcoef(df_res[col], X_scaled[:, j])[0, 1] for j in range(X_scaled.shape[1])]
            correlations.append(corr_dim)
        
        loadings = pd.DataFrame(
            np.array(correlations).T, 
            columns=[f'{method.upper()}_{i+1}' for i in range(len(comp_cols))], 
            index=feature_names
        )

    # Plot grande y colorido
    loadings.plot(kind='bar', figsize=(18, 10), colormap='Set1', edgecolor='black', alpha=0.8)
    plt.axhline(0, color='black', linewidth=1.2)
    plt.title(f'Contribución de Características ({method.upper()})', fontsize=18)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    return loadings


def embedding_feature_correlation(model, feature_names, method='pca', X_scaled=None, df_res=None):
    """
    Si es PCA, extrae los componentes principales (loadings lineales). 
    Si es t-SNE/UMAP, calcula la correlación de Spearman entre las features originales y las dimensiones.
    """
    if method.lower() == 'pca':
        loadings = pd.DataFrame(model.components_.T, 
                                columns=[f'PC{i+1}' for i in range(model.n_components)], 
                                index=feature_names)
        title_suffix = "Linear Loadings"
        y_label = "Component Weight"
    else:
        if X_scaled is None or df_res is None:
            print(f"❌ Error: Para {method} necesitas pasar 'X_scaled' y 'df_res' a la función.")
            return None
        
        # --- CORRECCIÓN: Usar correlación de Spearman para espacios no lineales ---
        correlations = []
        comp_cols = [c for c in df_res.columns if 'Comp' in c or 'dim' in c]
        
        for col in comp_cols:
            # rho de Spearman ignora la linealidad estricta y se centra en la monotonicidad
            corr_dim = [stats.spearmanr(df_res[col], X_scaled[:, j])[0] for j in range(X_scaled.shape[1])]
            correlations.append(corr_dim)
        
        loadings = pd.DataFrame(
            np.array(correlations).T, 
            columns=[f'{method.upper()}_{i+1}' for i in range(len(comp_cols))], 
            index=feature_names
        )
        title_suffix = "Spearman Rank Correlation"
        y_label = "Spearman Rho (\u03C1)"

    # Plot grande y colorido
    loadings.plot(kind='bar', figsize=(18, 10), colormap='Set1', edgecolor='black', alpha=0.8)
    plt.axhline(0, color='black', linewidth=1.2)
    
    # Títulos ajustados académicamente
    plt.title(f'Feature Contribution ({method.upper()}) - {title_suffix}', fontsize=18)
    plt.ylabel(y_label, fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.tight_layout()
    plt.show()
    
    return loadings

def plot_split_heatmaps(df, separate_by_target=False):
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1. Tabular group
    tabular_cols = [
        'Target', 'RMP_mean', 'R_in_mean', 'C_in_mean', 
        'EPSC_freq', 'EPSC_amp_mean', 'IPSC_freq', 'IPSC_amp_mean',
        'Rheobase_x6', 'AP_Threshold', 'Membrane_Depol', 'AP_AHP', 
        'AP_Amplitude', 'AP_HalfWidth'
    ]
    
    # 2. Current stats group
    stats_suffixes = ('_mean', '_median', '_min', '_max', '_std', '_slope', '_q1', '_q3', '_moving_avg_mean')
    current_stats_cols = ['Target'] + [col for col in df.columns if col.endswith(stats_suffixes)]

    # Filter existing columns
    tab_cols_final = [c for c in tabular_cols if c in df.columns]
    cur_cols_final = [c for c in current_stats_cols if c in df.columns]

    # --- Define datasets ---
    datasets = {}

    if separate_by_target:
        if 'Target' not in df.columns:
            raise ValueError("No existe la columna 'Target' en el DataFrame")

        datasets = {
            "Target 0": df[df['Target'] == 0],
            "Target 1": df[df['Target'] == 1]
        }
    else:
        datasets = {"All Data": df}

    # --- Loop over datasets ---
    for name, data in datasets.items():

        if len(data) < 2:
            print(f"Skipping {name} (not enough samples)")
            continue

        # --- Plot 1 ---
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            data[tab_cols_final].corr(),
            annot=True, fmt=".2f",
            cmap='RdBu_r', center=0, vmin=-1, vmax=1
        )
        plt.title(f'Heatmap A ({name}): Tabular Metrics', fontsize=16)
        plt.tight_layout()
        plt.show()

        # --- Plot 2 ---
        plt.figure(figsize=(16, 12))
        sns.heatmap(
            data[cur_cols_final].corr(),
            annot=True, annot_kws={"size": 7},
            fmt=".2f",
            cmap='RdBu_r', center=0, vmin=-1, vmax=1
        )
        plt.title(f'Heatmap B ({name}): Current Stats', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()


def plot_key_metrics_heatmap(df):
    # Seleccionamos solo las métricas resumen
    key_cols = [
        'Target', 'RMP_mean', 'R_in_mean', 'C_in_mean', 
        'EPSC_freq', 'EPSC_amp_mean', 'IPSC_freq', 'IPSC_amp_mean',
        'Rheobase_x6', 'AP_Threshold', 'Membrane_Depol', 'AP_AHP', 'AP_Amplitude', 'AP_HalfWidth'
    ]

    
    # Filtramos el dataframe y calculamos correlación
    corr_matrix = df[key_cols].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, 
                annot=True, 
                fmt=".2f", 
                cmap='RdBu_r', # Rojo (positivo), Azul (negativo)
                center=0,
                linewidths=1,
                vmin=-1, vmax=1)

    plt.title('Correlación de Métricas Biofísicas Clave', fontsize=16)
    plt.tight_layout()
    plt.show()

def plot_k_currents_heatmap(df):
    # Filtramos todas las columnas que empiecen por 'K_Sweep'
    current_cols = [c for c in df.columns if 'K_Sweep' in c or 'Target' in c]
    
    corr_matrix = df[current_cols].corr()

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, cmap='magma', annot=False) # Sin números porque son muchas
    plt.title('Mapa de Calor: Dinámica de Corrientes de Potasio', fontsize=16)
    plt.show()

def plot_fr_currents_heatmap(df):
    # Filtramos todas las columnas que empiecen por 'FR_Sweep'
    current_cols = [c for c in df.columns if 'FR_Sweep' in c or 'Target' in c]
    
    corr_matrix = df[current_cols].corr()

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, cmap='magma', annot=False) # Sin números porque son muchas
    plt.title('Mapa de Calor: Dinámica de Corrientes de Fr', fontsize=16)
    plt.show()


def plot_ih_currents_heatmap(df):
    # Filtramos todas las columnas que empiecen por 'Ih_Sweep'
    current_cols = [c for c in df.columns if 'Ih_Sweep' in c or 'Target' in c]
    
    corr_matrix = df[current_cols].corr()

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, cmap='magma', annot=False) # Sin números porque son muchas
    plt.title('Mapa de Calor: Dinámica de Corrientes de Ih', fontsize=16)
    plt.show()

def plot_target_correlation(df):
    # Calculamos correlación de todo contra la columna 'Target'
    target_corr = df.drop(columns=['Cell_ID', 'Phenotype']).corr()['Target'].sort_values(ascending=False)

    # print("Target correlations: ", target_corr)
    
    # Convertimos a DataFrame para seaborn
    plt.figure(figsize=(6, 12))
    sns.heatmap(target_corr.to_frame()[1:], 
                annot=True, 
                cmap='coolwarm', 
                cbar=False,
                fmt=".2f")
    
    plt.title('¿Qué variables definen la Patología?', fontsize=14)
    plt.show()


def plot_mutual_information(X_scaled, y, feature_names):
    """
    Calcula la Información Mutua y la visualiza como un heatmap 1D, 
    idéntico al estilo de la correlación de Pearson.
    """
    # 1. Calcular Información Mutua
    mi_scores = mutual_info_classif(X_scaled, y, random_state=config.ML_SETTINGS["random_state"]) 
    
    # 2. Crear una Serie ordenada
    mi_series = pd.Series(mi_scores, index=feature_names).sort_values(ascending=False)
    # print("Mutual Information scores:\n", mi_series)
    
    # 3. Convertir a DataFrame y plotear como Heatmap
    plt.figure(figsize=(6, 12))
    # Usamos 'Reds' o 'rocket_r' porque MI va de 0 a infinito (no hay negativos)
    sns.heatmap(mi_series.to_frame(name='Mutual Information'), 
                annot=True, 
                cmap='coolwarm', 
                cbar=False,
                fmt=".3f")
    
    plt.title('Non-Linear Feature Importance (Mutual Info)', fontsize=14)
    plt.show()
    
    return mi_series

# Para ejecutarlo:
# mi_results = plot_mutual_information_heatmap(X_s, y, f_names)

def optimize_and_apply_kmeans(X_s, y, f_names, original_df, max_k=5):
    """
    Evaluates the optimal number of clusters using Silhouette Analysis,
    applies K-Means, and plots the results against true biological phenotypes.
    
    Parameters:
    - X_s: NumPy array or DataFrame of scaled features.
    - y: Series or array of the true target phenotypes.
    - f_names: List of strings representing the feature names.
    - original_df: The original pandas DataFrame.
    """    
    # 1. Silhouette Analysis
    best_k = 2
    best_score = -1
    silhouette_scores = []
    
    for k in range(2, max_k + 1):
        kmeans = KMeans(
                        n_clusters=k, 
                        random_state=config.ML_SETTINGS["random_state"], 
                        n_init=config.ML_SETTINGS["kmeans_n_init"]
                    )
        cluster_labels = kmeans.fit_predict(X_s)
        
        score = silhouette_score(X_s, cluster_labels)
        silhouette_scores.append((k, score))
        print(f"k={k} | Silhouette Score: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_k = k
            
    print(f"\nOptimal number of clusters identified: k={best_k} (Score: {best_score:.4f})")
    
    # 2. Apply the optimal K-Means model
    final_kmeans = KMeans(n_clusters=best_k, random_state=config.ML_SETTINGS["random_state"], n_init=10)
    original_df['Cluster_Label'] = final_kmeans.fit_predict(X_s)
    original_df['True_Phenotype'] = y.values if isinstance(y, pd.Series) else y
    
    # 3. Dimensionality Reduction for 2D Plotting (PCA)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_s)
    original_df['PC1'] = X_pca[:, 0]
    original_df['PC2'] = X_pca[:, 1]
    
    # 4. Visual Comparison: Unsupervised vs. True Phenotype
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Panel A: Silhouette Optimization Curve
    k_values, scores = zip(*silhouette_scores)
    axes[0].plot(k_values, scores, marker='o', linestyle='--', color='teal')
    axes[0].set_title('Silhouette Optimization')
    axes[0].set_xlabel('Number of Clusters ($k$)')
    axes[0].set_ylabel('Average Silhouette Score')
    axes[0].set_xticks(k_values)
    axes[0].grid(True, alpha=0.3)
    
    # Panel B: Unsupervised Clusters (What the machine sees)
    sns.scatterplot(data=original_df, x='PC1', y='PC2', hue='Cluster_Label', 
                    palette='viridis', ax=axes[1], s=80, alpha=0.8)
    axes[1].set_title(f'K-Means Clustering ($k$={best_k})')
    
    # Panel C: True Biological Phenotype (Ground Truth)
    # Adjust palette depending on your exact labels in 'y'
    sns.scatterplot(data=original_df, x='PC1', y='PC2', hue='Phenotype', 
                    palette={'Control': config.COLORS["Control"], 'Pathological': config.COLORS["Pathological"]},
                    ax=axes[2], s=80, alpha=0.8)
    
    axes[2].set_title('True Biological Phenotype')
    
    plt.tight_layout()
    plt.show()
    
    return original_df, best_k, silhouette_scores

def optimize_and_apply_kmeans_umap(X_s, y, f_names, original_df, max_k=5):
    """
    Evaluates the optimal number of clusters using Silhouette Analysis,
    applies K-Means, and plots the results against true biological phenotypes.
    
    Parameters:
    - X_s: NumPy array or DataFrame of scaled features.
    - y: Series or array of the true target phenotypes.
    - f_names: List of strings representing the feature names.
    - original_df: The original pandas DataFrame.
    """    
    # 1. Silhouette Analysis
    best_k = 2
    best_score = -1
    silhouette_scores = []
    
    for k in range(2, max_k + 1):
        kmeans = KMeans(
                        n_clusters=k, 
                        random_state=config.ML_SETTINGS["random_state"], 
                        n_init=config.ML_SETTINGS["kmeans_n_init"]
                    )
        cluster_labels = kmeans.fit_predict(X_s)
        
        score = silhouette_score(X_s, cluster_labels)
        silhouette_scores.append((k, score))
        print(f"k={k} | Silhouette Score: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_k = k
            
    print(f"\nOptimal number of clusters identified: k={best_k} (Score: {best_score:.4f})")
    
    # 2. Apply the optimal K-Means model
    final_kmeans = KMeans(n_clusters=best_k, random_state=config.ML_SETTINGS["random_state"], n_init=10)
    original_df['Cluster_Label'] = final_kmeans.fit_predict(X_s)
    original_df['True_Phenotype'] = y.values if isinstance(y, pd.Series) else y
    
    # 3. Dimensionality Reduction for 2D Plotting (PCA)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_s)
    original_df['PC1'] = X_pca[:, 0]
    original_df['PC2'] = X_pca[:, 1]
    
    # 4. Visual Comparison: Unsupervised vs. True Phenotype
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Panel A: Silhouette Optimization Curve
    k_values, scores = zip(*silhouette_scores)
    axes[0].plot(k_values, scores, marker='o', linestyle='--', color='teal')
    axes[0].set_title('Silhouette Optimization')
    axes[0].set_xlabel('Number of Clusters ($k$)')
    axes[0].set_ylabel('Average Silhouette Score')
    axes[0].set_xticks(k_values)
    axes[0].grid(True, alpha=0.3)
    
    # Panel B: Unsupervised Clusters (What the machine sees)
    sns.scatterplot(data=original_df, x='PC1', y='PC2', hue='Cluster_Label', 
                    palette='viridis', ax=axes[1], s=80, alpha=0.8)
    axes[1].set_title(f'K-Means Clustering ($k$={best_k})')
    
    # Panel C: True Biological Phenotype (Ground Truth)
    # Adjust palette depending on your exact labels in 'y'
    sns.scatterplot(data=original_df, x='PC1', y='PC2', hue='Phenotype', 
                    palette={'Control': config.COLORS["Control"], 'Pathological': config.COLORS["Pathological"]},
                    ax=axes[2], s=80, alpha=0.8)
    
    axes[2].set_title('True Biological Phenotype')
    
    plt.tight_layout()
    plt.show()
    
    return original_df, best_k, silhouette_scores


def optimize_and_apply_hdbscan_umap(
    X_s,
    y,
    f_names,
    original_df,
    min_cluster_size=5,
    min_samples=1,
    cluster_selection_method='eom'
):
    """
    Applies HDBSCAN clustering, computes a 2D UMAP embedding, and compares:
      1) HDBSCAN clusters on UMAP space
      2) True biological phenotypes on the same UMAP space

    Parameters
    ----------
    X_s : np.ndarray or pd.DataFrame
        Scaled feature matrix.
    y : pd.Series or np.ndarray
        True biological phenotype labels.
    f_names : list
        Feature names (kept for compatibility with the thesis pipeline).
    original_df : pd.DataFrame
        Original dataframe to augment with clustering and embedding results.
    min_cluster_size : int, default=5
        Minimum size of clusters for HDBSCAN.
    min_samples : int, default=1
        Controls conservativeness of noise assignment.
    cluster_selection_method : str, default='eom'
        HDBSCAN cluster selection method ('eom' or 'leaf').
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import umap.umap_ as umap
    import hdbscan

    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    plot_df = original_df.copy()

    # Store true phenotype consistently
    plot_df['True_Phenotype'] = y.values if isinstance(y, pd.Series) else y

    # -------------------------
    # 1. UMAP embedding
    # -------------------------
    umap_model = umap.UMAP(
        n_neighbors=config.CLUST_SETTINGS["umap_n_neighbors"],
        min_dist=config.CLUST_SETTINGS["umap_min_dist"],
        n_components=2,
        metric='euclidean',
        random_state=config.ML_SETTINGS["random_state"]
    )

    X_umap = umap_model.fit_transform(X_s)
    plot_df['UMAP1'] = X_umap[:, 0]
    plot_df['UMAP2'] = X_umap[:, 1]

    # -------------------------
    # 2. HDBSCAN clustering
    # -------------------------
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method=cluster_selection_method
    )

    plot_df['Cluster_Label'] = clusterer.fit_predict(X_s)
    plot_df['Cluster_Probability'] = clusterer.probabilities_

    # -------------------------
    # 3. Summary statistics
    # -------------------------
    labels = plot_df['Cluster_Label'].values
    unique_labels = sorted(np.unique(labels))

    n_clusters = len([lab for lab in unique_labels if lab != -1])
    n_noise = np.sum(labels == -1)
    noise_pct = 100 * n_noise / len(labels)

    print("HDBSCAN clustering completed.")
    print(f"Number of clusters found: {n_clusters}")
    print(f"Number of noise points: {n_noise} ({noise_pct:.1f}%)")

    # -------------------------
    # 4. External validation
    # -------------------------
    ari = adjusted_rand_score(plot_df['True_Phenotype'], plot_df['Cluster_Label'])
    nmi = normalized_mutual_info_score(plot_df['True_Phenotype'], plot_df['Cluster_Label'])

    print(f"Adjusted Rand Index (ARI): {ari:.3f}")
    print(f"Normalized Mutual Information (NMI): {nmi:.3f}")

    # -------------------------
    # 5. Palettes
    # -------------------------
    phenotype_palette = {
        'Control': config.COLORS["Control"],
        'Pathological': config.COLORS["Pathological"]
    }

    cluster_ids = [lab for lab in unique_labels if lab != -1]
    cluster_colors = sns.color_palette("viridis", n_colors=max(len(cluster_ids), 1))
    cluster_palette = dict(zip(cluster_ids, cluster_colors))

    # -------------------------
    # 6. Plot
    # -------------------------
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # Panel A: HDBSCAN summary panel instead of silhouette optimization
    axes[0].axis('off')
    summary_text = (
        "HDBSCAN Summary\n\n"
        f"min_cluster_size = {min_cluster_size}\n"
        f"min_samples = {min_samples}\n"
        f"selection = {cluster_selection_method}\n\n"
        f"Clusters found = {n_clusters}\n"
        f"Noise points = {n_noise} ({noise_pct:.1f}%)\n\n"
        f"ARI = {ari:.3f}\n"
        f"NMI = {nmi:.3f}"
    )
    axes[0].text(
        0.05, 0.95, summary_text,
        transform=axes[0].transAxes,
        fontsize=12,
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#f5f5f5', edgecolor='gray')
    )
    axes[0].set_title('HDBSCAN Summary')

    # Masks for clustered points vs noise
    noise_mask = plot_df['Cluster_Label'] == -1
    cluster_mask = ~noise_mask

    # Panel B: UMAP colored by HDBSCAN labels
    if cluster_mask.sum() > 0:
        sns.scatterplot(
            data=plot_df.loc[cluster_mask],
            x='UMAP1',
            y='UMAP2',
            hue='Cluster_Label',
            palette=cluster_palette,
            ax=axes[1],
            s=80,
            alpha=0.85,
            edgecolor='black',
            linewidth=0.3
        )

    if noise_mask.sum() > 0:
        axes[1].scatter(
            plot_df.loc[noise_mask, 'UMAP1'],
            plot_df.loc[noise_mask, 'UMAP2'],
            c='lightgray',
            s=80,
            alpha=0.85,
            edgecolor='black',
            linewidth=0.3,
            label='Noise (-1)'
        )

    axes[1].set_title('UMAP + HDBSCAN Clustering')
    axes[1].set_xlabel('UMAP 1')
    axes[1].set_ylabel('UMAP 2')
    axes[1].legend(title='Cluster_Label')

    # Panel C: Same UMAP, colored by true biological phenotype
    sns.scatterplot(
        data=plot_df,
        x='UMAP1',
        y='UMAP2',
        hue='True_Phenotype',
        palette=phenotype_palette,
        ax=axes[2],
        s=80,
        alpha=0.85,
        edgecolor='black',
        linewidth=0.3
    )
    axes[2].set_title(
        f'True Biological Phenotype\nARI={ari:.3f} | NMI={nmi:.3f}'
    )
    axes[2].set_xlabel('UMAP 1')
    axes[2].set_ylabel('UMAP 2')
    axes[2].legend(title='Phenotype')

    plt.tight_layout()
    plt.show()

    return plot_df, clusterer, ari, nmi

def hdbscan_parameter_sweep(
    X_s,
    y,
    min_cluster_size_values=range(3, 11),
    min_samples_values=range(1, 8),
    metric='euclidean',
    cluster_selection_method='eom'
):
    """
    Performs a parameter sweep over HDBSCAN hyperparameters and returns
    a dataframe with clustering metrics for thesis-ready comparison.

    Parameters
    ----------
    X_s : np.ndarray or pd.DataFrame
        Scaled feature matrix.
    y : pd.Series or np.ndarray
        True biological phenotype labels.
    min_cluster_size_values : iterable
        Values to test for HDBSCAN min_cluster_size.
    min_samples_values : iterable
        Values to test for HDBSCAN min_samples.
    metric : str
        Distance metric for HDBSCAN.
    cluster_selection_method : str
        'eom' or 'leaf'.

    Returns
    -------
    results_df : pd.DataFrame
        DataFrame summarizing parameter combinations and validation metrics.
    """

    import numpy as np
    import pandas as pd
    import hdbscan
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    y_true = y.values if isinstance(y, pd.Series) else np.asarray(y)

    results = []

    for min_cluster_size in min_cluster_size_values:
        for min_samples in min_samples_values:

            # Optional safety rule: many users keep min_samples <= min_cluster_size
            if min_samples > min_cluster_size:
                continue

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric=metric,
                cluster_selection_method=cluster_selection_method
            )

            labels = clusterer.fit_predict(X_s)

            unique_labels = np.unique(labels)
            n_clusters = len([lab for lab in unique_labels if lab != -1])
            n_noise = np.sum(labels == -1)
            noise_fraction = n_noise / len(labels)

            ari = adjusted_rand_score(y_true, labels)
            nmi = normalized_mutual_info_score(y_true, labels)

            mean_probability = np.nan
            if hasattr(clusterer, "probabilities_"):
                mean_probability = np.mean(clusterer.probabilities_)

            results.append({
                'min_cluster_size': min_cluster_size,
                'min_samples': min_samples,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'noise_fraction': noise_fraction,
                'ARI': ari,
                'NMI': nmi,
                'mean_membership_probability': mean_probability
            })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by=['ARI', 'NMI', 'noise_fraction'],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    return results_df

def plot_hdbscan_parameter_sweep(results_df):
    """
    Plots thesis-ready heatmaps for ARI, NMI, and noise fraction
    across min_cluster_size and min_samples.
    """

    import matplotlib.pyplot as plt
    import seaborn as sns

    ari_pivot = results_df.pivot(
        index='min_cluster_size',
        columns='min_samples',
        values='ARI'
    )

    nmi_pivot = results_df.pivot(
        index='min_cluster_size',
        columns='min_samples',
        values='NMI'
    )

    noise_pivot = results_df.pivot(
        index='min_cluster_size',
        columns='min_samples',
        values='noise_fraction'
    )

    cluster_pivot = results_df.pivot(
        index='min_cluster_size',
        columns='min_samples',
        values='n_clusters'
    )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    sns.heatmap(
        ari_pivot,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=axes[0],
        cbar_kws={'label': 'ARI'}
    )
    axes[0].set_title('HDBSCAN Parameter Sweep: ARI')
    axes[0].set_xlabel('min_samples')
    axes[0].set_ylabel('min_cluster_size')

    sns.heatmap(
        nmi_pivot,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=axes[1],
        cbar_kws={'label': 'NMI'}
    )
    axes[1].set_title('HDBSCAN Parameter Sweep: NMI')
    axes[1].set_xlabel('min_samples')
    axes[1].set_ylabel('min_cluster_size')

    sns.heatmap(
        noise_pivot,
        annot=True,
        fmt=".2f",
        cmap="magma_r",
        linewidths=0.5,
        ax=axes[2],
        cbar_kws={'label': 'Noise Fraction'}
    )
    axes[2].set_title('HDBSCAN Parameter Sweep: Noise Fraction')
    axes[2].set_xlabel('min_samples')
    axes[2].set_ylabel('min_cluster_size')

    sns.heatmap(
        cluster_pivot,
        annot=True,
        fmt=".0f",
        cmap="crest",
        linewidths=0.5,
        ax=axes[3],
        cbar_kws={'label': 'Number of Clusters'}
    )
    axes[3].set_title('HDBSCAN Parameter Sweep: Clusters Found')
    axes[3].set_xlabel('min_samples')
    axes[3].set_ylabel('min_cluster_size')

    plt.tight_layout()
    plt.show()

def summarize_hdbscan_sweep(results_df, top_n=10):
    """
    Returns the top parameter settings ranked by ARI, NMI, and lower noise fraction.
    """
    summary_cols = [
        'min_cluster_size',
        'min_samples',
        'n_clusters',
        'n_noise',
        'noise_fraction',
        'ARI',
        'NMI',
        'mean_membership_probability'
    ]

    return results_df[summary_cols].head(top_n)  
  
def profile_clusters_with_stats(df, feature_cols, plot_it=False, save_it=False, output_dir="outputs/Figures/Clustering_stats"):
    """
    Calculates cluster means, performs statistical tests, prints a comprehensive 
    summary table with p-values, and generates individual feature plots.
    """
    print("--- Automatic Biophysical Cluster Profiling with Statistics ---")
    
    # 1. Calculate the means and transpose so features are rows
    cluster_means = df.groupby('Cluster_Label')[feature_cols].mean().T.round(3)
    clusters = df['Cluster_Label'].dropna().unique()
    k_clusters = len(clusters)
    
    # 2. Run statistical tests and store the formatted p-values
    p_value_strings = {}
    
    for feature in feature_cols:
        groups = [df[df['Cluster_Label'] == c][feature].dropna() for c in sorted(clusters)]
        
        if k_clusters == 2:
            stat, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            test_name = "Welch's T-test"
        elif k_clusters > 2:
            stat, p_val = stats.f_oneway(*groups)
            test_name = "ANOVA"
        else:
            p_val = 1.0
            test_name = "N/A"
            
        # Format for the table and plots
        if p_val < 0.001:
            p_str = "< 0.001 ***"
        elif p_val < 0.01:
            p_str = f"{p_val:.3f} **"
        elif p_val < 0.05:
            p_str = f"{p_val:.3f} *"
        else:
            p_str = f"{p_val:.3f} (ns)"
            
        p_value_strings[feature] = p_str

    # 3. Add the p-values as a new column to our table
    cluster_means['p-value'] = pd.Series(p_value_strings)
    
    print("\nAverage Values per Cluster:")
    print(cluster_means)
    print("-" * 50)
    
    # 4. Generate and Save the plots
    if plot_it or save_it:
        for feature in feature_cols:
            # Capture the figure object
            fig = plt.figure(figsize=(6, 5)) 
            
            sns.boxplot(
                data=df, x='Cluster_Label', y=feature,
                hue='Cluster_Label', palette='pastel', legend=False 
            )
            
            sns.swarmplot(
                data=df, x='Cluster_Label', y=feature,
                color='black', alpha=0.6, size=5
            )
            
            plt.title(f'{feature} by Cluster\n{test_name}: {p_value_strings[feature]}', 
                      fontsize=14, fontweight='bold')
            plt.xlabel('Unsupervised Cluster (K-Means)', fontsize=12)
            plt.ylabel(feature, fontsize=12)
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            # --- THE NEW SAVING CALL ---
            if save_it:
                # Hand the figure off to your custom saving function
                save_stats_plot_in_outputs(fig, feature, output_dir)
            
            # Show or Close
            if plot_it:
                plt.show() 
            else:
                plt.close(fig) # Prevent memory leaks


def profile_clusters_with_fdr(df, feature_cols, plot_it = False, save_it=False, output_dir="outputs/Figures/Clustering_FDR"):
    """
    Calculates cluster means, performs statistical tests, applies Benjamini-Hochberg 
    FDR correction, and generates individual feature plots.
    """
    print("--- Automatic Biophysical Cluster Profiling (with FDR Correction) ---")
    
    # 1. Calculate the means and transpose
    cluster_means = df.groupby('Cluster_Label')[feature_cols].mean().T.round(3)
    clusters = df['Cluster_Label'].dropna().unique()
    k_clusters = len(clusters)
    
    raw_p_values = []
    test_names = []
    
    # 2. Calculate raw p-values for all features
    for feature in feature_cols:
        groups = [df[df['Cluster_Label'] == c][feature].dropna() for c in sorted(clusters)]
        
        if k_clusters == 2:
            stat, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            test_names.append("Welch's T-test")
        elif k_clusters > 2:
            stat, p_val = stats.f_oneway(*groups)
            test_names.append("ANOVA")
        else:
            p_val = 1.0
            test_names.append("N/A")
            
        raw_p_values.append(p_val)
        
    # 3. Apply Benjamini-Hochberg (FDR) correction
    # This adjusts the p-values based on the number of tests performed
    reject, pvals_corrected, _, _ = multipletests(
                                                raw_p_values,
                                                alpha=config.ML_SETTINGS["fdr_alpha"],
                                                method='fdr_bh'
                                                )    
    
    # 4. Format strings for the table and plots
    adj_p_strings = []
    for p_val in pvals_corrected:
        if pd.isna(p_val): # Handle NaN values from zero-variance or constant features
            adj_p_strings.append("N/A")
        elif p_val < 0.001:
            adj_p_strings.append("< 0.001 ***")
        elif p_val < 0.01:
            adj_p_strings.append(f"{p_val:.3f} **")
        elif p_val < 0.05:
            adj_p_strings.append(f"{p_val:.3f} *")
        else:
            adj_p_strings.append(f"{p_val:.3f} (ns)")
            
    # Add both raw and adjusted p-values to the table for maximum transparency
    cluster_means['Raw p-value'] = [f"{p:.4f}" for p in raw_p_values]
    cluster_means['Adj p-value (FDR)'] = adj_p_strings
    
    print("\nAverage Values per Cluster with Statistical Significance:")
    print(cluster_means)
    print("-" * 65)
    
    if plot_it or save_it:
        # 5. Generate the plots with Adjusted p-values in the title
        for i, feature in enumerate(feature_cols):
            # Capture the figure object
            fig = plt.figure(figsize=(6, 5)) 
            
            sns.boxplot(
                data=df, 
                x='Cluster_Label', 
                y=feature,
                hue='Cluster_Label', 
                palette='pastel',
                legend=False 
            )
            
            sns.swarmplot(
                data=df,
                x='Cluster_Label',
                y=feature,
                color='black',
                alpha=0.6,
                size=5
            )
            
            # Title now explicitly states the ADJUSTED p-value
            plt.title(f'{feature} by Cluster\n{test_names[i]} (FDR-adj): {adj_p_strings[i]}', 
                    fontsize=14, fontweight='bold')
            plt.xlabel('Unsupervised Cluster (K-Means)', fontsize=12)
            plt.ylabel(feature, fontsize=12)
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()

            # --- THE NEW SAVING CALL ---
            if save_it:
                # Hand the figure off to your custom saving function
                save_stats_plot_in_outputs(fig, feature, output_dir)
            
            # Show or Close
            if plot_it:
                plt.show() 
            else:
                plt.close(fig) # Prevent memory leaks
                    
    return cluster_means

def plot_knn_heatmaps(df_clustered):
    # 1. Get the raw counts
    counts_table = pd.crosstab(df_clustered['Cluster_Label'], df_clustered['True_Phenotype'])

    # 2. Get the percentages
    percent_table = pd.crosstab(df_clustered['Cluster_Label'], df_clustered['True_Phenotype'], normalize='index') * 100

    # --- PROFESSIONAL VISUALIZATION ---
    sns.set_theme(style="white") # Gives it a clean, modern background
    fig, axes = plt.subplots(1, 2, figsize=(14, 5)) # 1 row, 2 columns

    # Plot 1: Raw Counts Heatmap
    sns.heatmap(counts_table, 
                annot=True, 
                fmt='d',           # 'd' formats the numbers as whole integers
                cmap='Blues',      # A clean blue color palette
                cbar_kws={'label': 'Number of Cells'},
                ax=axes[0])

    axes[0].set_title('Cluster Counts by Phenotype', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('True Biological Phenotype', fontsize=12)
    axes[0].set_ylabel('Unsupervised Cluster Label', fontsize=12)

    # Plot 2: Purity Percentages Heatmap
    sns.heatmap(percent_table, 
                annot=True, 
                fmt='.1f',         # '.1f' keeps one decimal place (e.g., 85.5)
                cmap='Greens',     # A distinct green palette for percentages
                vmin=0, vmax=100,  # Locks the color scale to exactly 0-100%
                cbar_kws={'label': 'Percentage within Cluster (%)'},
                ax=axes[1])

    axes[1].set_title('Cluster Purity (Composition %)', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('True Biological Phenotype', fontsize=12)
    axes[1].set_ylabel('') # Hide Y label on the second plot to keep it clean

    plt.tight_layout()
    plt.show()

def plot_hdbscan_heatmaps(plot_df):
    # Optional: rename noise for readability
    plot_df['Cluster_Label_Display'] = plot_df['Cluster_Label'].astype(str)
    plot_df.loc[plot_df['Cluster_Label'] == -1, 'Cluster_Label_Display'] = 'Noise (-1)'

    # Counts table: rows = HDBSCAN clusters, cols = true phenotype
    counts_hdb = pd.crosstab(
        plot_df['Cluster_Label_Display'],
        plot_df['True_Phenotype']
    )

    # Percentage within each cluster
    percent_hdb = counts_hdb.div(counts_hdb.sum(axis=1), axis=0) * 100

    # --- Visualization of cluster composition ---
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(
        counts_hdb,
        annot=True,
        fmt='d',
        cmap='Blues',
        cbar_kws={'label': 'Number of Cells'},
        ax=axes[0]
    )
    axes[0].set_title('HDBSCAN Cluster Counts by Phenotype', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('True Biological Phenotype', fontsize=12)
    axes[0].set_ylabel('HDBSCAN Cluster Label', fontsize=12)

    sns.heatmap(
        percent_hdb,
        annot=True,
        fmt='.1f',
        cmap='Greens',
        vmin=0,
        vmax=100,
        cbar_kws={'label': 'Percentage within Cluster (%)'},
        ax=axes[1]
    )
    axes[1].set_title('HDBSCAN Cluster Purity (Composition %)', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('True Biological Phenotype', fontsize=12)
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.show()

def plot_knn_hdbscan_comparison(df_knn, df_hdbscan):
    # =========================================================
    # LABEL → COLOR MAPPINGS
    # =========================================================

    # True phenotype labels
    phenotype_palette = {
        "Control": config.COLORS["Control"],
        "Pathological": config.COLORS["Pathological"]
    }

    # KMeans labels
    # 1 = Control
    # 0 = Pathological
    kmeans_palette = {
        "1": config.COLORS["Control"],
        "0": config.COLORS["Pathological"]
    }

    # HDBSCAN labels
    # 1 = Control
    # 0 = Pathological
    # -1 = Noise
    hdbscan_palette = {
        1: config.COLORS["Control"],
        0: config.COLORS["Pathological"],
        -1: config.COLORS["Noise"]
    }

    # =========================================================
    # PREP DATA
    # =========================================================
    df_kmeans_umap = df_knn.copy()

    df_kmeans_umap['UMAP1'] = df_hdbscan['UMAP1'].values
    df_kmeans_umap['UMAP2'] = df_hdbscan['UMAP2'].values

    # Convert to string because seaborn hue uses strings here
    df_kmeans_umap['KMeans_Label'] = (
        df_kmeans_umap['Cluster_Label']
        .astype(str)
    )

    # =========================================================
    # CREATE FIGURE
    # =========================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # =========================================================
    # LEFT — TRUE PHENOTYPE
    # =========================================================
    sns.scatterplot(
        data=df_hdbscan,
        x='UMAP1',
        y='UMAP2',
        hue='True_Phenotype',
        palette=phenotype_palette,
        s=90,
        edgecolor='black',
        linewidth=0.3,
        ax=axes[0]
    )

    axes[0].set_title(
        'UMAP Colored by True Phenotype',
        fontsize=13,
        fontweight='bold'
    )

    # =========================================================
    # MIDDLE — KMEANS
    # =========================================================
    sns.scatterplot(
        data=df_kmeans_umap,
        x='UMAP1',
        y='UMAP2',
        hue='KMeans_Label',
        palette=kmeans_palette,
        s=80,
        alpha=0.85,
        edgecolor='black',
        linewidth=0.3,
        ax=axes[1]
    )

    axes[1].set_title(
        'UMAP Colored by K-means Labels',
        fontsize=13,
        fontweight='bold'
    )

    # =========================================================
    # RIGHT — HDBSCAN
    # =========================================================
    sns.scatterplot(
        data=df_hdbscan,
        x='UMAP1',
        y='UMAP2',
        hue='Cluster_Label',
        palette=hdbscan_palette,
        s=90,
        alpha=0.9,
        edgecolor='black',
        linewidth=0.4,
        ax=axes[2]
    )

    axes[2].set_title(
        'UMAP Colored by HDBSCAN Labels',
        fontsize=13,
        fontweight='bold'
    )

    # =========================================================
    # COMMON FORMATTING
    # =========================================================
    for ax in axes:
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')

    plt.tight_layout()
    plt.show()


def plot_violin(df, data_df, num_plots = 10):
    # 1. Get the top 6 features (even if not strictly significant, they are the strongest trends)
    num_plots = 6
    top_features = df['Feature'].head(num_plots).tolist()

    print(f"Plotting the top {num_plots} highest-trending features (Univariate Analysis)...")

    cols = 3
    rows = math.ceil(len(top_features) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() 

    for i, feature in enumerate(top_features):
        sns.violinplot(
            data=data_df, 
            x='Phenotype', 
            y=feature, 
            hue='Phenotype',
            palette={'Control': '#2ca02c', 'Pathological': '#d62728'},
            ax=axes[i],
            inner="quartile",
            legend=False
        )
        # Show the Raw P-Value instead of FDR so users can see the trend
        raw_p = df.loc[df['Feature'] == feature, 'Raw_p_value'].values[0]
        
        axes[i].set_title(f"{feature}\n(Raw p-val: {raw_p:.3f})", fontweight='bold')
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Measurement')

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

def plot_class_balance(data_df):
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(
        data=data_df,
        x='Phenotype',
        hue='Phenotype',
        palette={'Control': '#2ca02c', 'Pathological': '#d62728'},
        legend=False
    )

    plt.title('Dataset Class Balance')
    plt.ylabel('Number of Cells')

    total = len(data_df)

    for p in ax.patches:
        count = int(p.get_height())
        perc = count / total * 100

        x = p.get_x() + p.get_width()/2
        y = p.get_height()

        ax.annotate(
            f'{count}\n({perc:.1f}%)',
            (x, y),
            ha='center',
            va='bottom'
        )

    ymax = max(p.get_height() for p in ax.patches)
    ax.set_ylim(0, ymax * 1.15)

    plt.show()