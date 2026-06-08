# src/data_io.py
import os
import pandas as pd
import matplotlib.pyplot as plt

# This dynamically finds the folder that contains data_io.py (the src/ folder), 
# and then goes one level up ("..") to find the absolute Project Root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def load_data(file_name, input_dir="outputs", **kwargs):
    """
    Safely loads a CSV or Excel file from the specified directory.
    Accepts any additional pandas arguments (like header=None) via **kwargs.
    """
    # 1. Convert relative paths from config into absolute paths automatically!
    if not os.path.isabs(input_dir):
        input_dir = os.path.join(PROJECT_ROOT, input_dir)
        
    # 2. Construct the full file path
    file_path = os.path.join(input_dir, file_name)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ Error: Could not find data file at {file_path}")
        
    print(f"📥 Loading data from: {file_path}")
    
    # 3. Dynamically choose the correct pandas reader!
    if file_name.endswith('.csv'):
        return pd.read_csv(file_path, **kwargs)
    elif file_name.endswith('.xlsx') or file_name.endswith('.xls'):
        return pd.read_excel(file_path, **kwargs)
    else:
        raise ValueError(f"❌ Error: Unsupported file format for {file_name}. Use .csv or .xlsx")

def save_data(df, file_name, output_dir="outputs"):
    """Safely saves a DataFrame to the specified directory."""
    
    # 1. Convert relative paths from config into absolute paths automatically!
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
        
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. Construct the full file path
    file_path = os.path.join(output_dir, file_name)
        
    df.to_csv(file_path, index=False)
    print(f"✅ Data successfully saved to: {file_path}")


def save_abf_plot_in_outputs(fig, cell_path, abf, output_dir="outputs/figures/raw", extra=""):
    abfID = abf.abfID
    abfProtocol = abf.protocol

    # 1. Make output_dir absolute (same pattern as save_data)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    # Normalize cell path
    cell_path = os.path.normpath(cell_path)
    parts = cell_path.split(os.sep)

    # Extract AFTER "Raw"
    if "Raw" in parts:
        raw_index = parts.index("Raw")
        relative_parts = parts[raw_index + 1:]
    else:
        relative_parts = parts[-2:]  # fallback

    # Build final folder
    folder = os.path.join(output_dir, *relative_parts)
    os.makedirs(folder, exist_ok=True)

    # Clean filename
    cell_name = relative_parts[-1].replace("-", "_")
    safe_protocol = abfProtocol.replace(" ", "_").replace("/", "-")

    filename = f"{cell_name}_{abfID}_{safe_protocol}{extra}.png"
    path = os.path.join(folder, filename)

    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ Figure saved to: {path}")
    return path


def save_stats_plot_in_outputs(fig, feature_name, output_dir="outputs/figures/stats"):
    """
    Saves dataset-wide population plots (like cluster boxplots) to the specified directory.
    """
    # 1. Convert relative paths to absolute (same pattern as save_data)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # 2. Clean the feature name to ensure a safe filename (no slashes or weird spaces)
    safe_feature = feature_name.replace("/", "_").replace(" ", "_")
    filename = f"ClusterProfile_{safe_feature}.png"

    # 3. Construct the final path
    path = os.path.join(output_dir, filename)

    # 4. Save the figure
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure saved to: {path}")

    return path

def save_clustering_plot_in_outputs(fig, model_name, output_dir="outputs/figures/clustering"):
    """
    Saves dataset-wide clustering plots to the specified directory.

    Parameters:
    - fig: matplotlib.figure.Figure instance to be saved.
    - model_name: Name of the model (e.g., 'pca', 'umap', 'tsne').
    - output_dir: Destination folder. Defaults to 'outputs/figures/clustering'.

    Returns:
    - path: The absolute or relative path where the figure was saved.
    """
    # 1. Convert relative paths to absolute (same pattern as save_data)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # 2. Clean the model name to ensure a safe filename (no slashes or spaces)
    safe_model_name = model_name.replace("/", "_").replace(" ", "_")
    filename = f"Cluster_{safe_model_name}.png"

    # 3. Construct the final path
    path = os.path.join(output_dir, filename)

    # 4. Save the figure
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ Figure saved to: {path}")

    return path