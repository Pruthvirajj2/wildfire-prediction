"""
Data Utilities Module
Helper functions for data processing and management
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
import yaml
import json
from typing import Dict, List, Tuple, Optional
import pickle


def load_config(config_path: str = "config/config.yaml") -> Dict:
    """
    Load configuration file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def save_config(config: Dict, config_path: str):
    """
    Save configuration file

    Args:
        config: Configuration dictionary
        config_path: Path to save config
    """
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_project_directories(base_path: str = "."):
    """
    Create project directory structure

    Args:
        base_path: Base project path
    """
    dirs = [
        "data/raw",
        "data/processed",
        "data/external",
        "models",
        "results/figures",
        "results/predictions",
        "logs"
    ]

    base_path = Path(base_path)

    for dir_path in dirs:
        (base_path / dir_path).mkdir(parents=True, exist_ok=True)

    print(f"Created project directories in {base_path}")


def save_geodataframe(gdf: gpd.GeoDataFrame, path: str, driver: str = "GeoJSON"):
    """
    Save GeoDataFrame to file

    Args:
        gdf: GeoDataFrame to save
        path: Output path
        driver: Output format (GeoJSON, GPKG, Shapefile)
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    gdf.to_file(path, driver=driver)
    print(f"Saved GeoDataFrame to {path}")


def load_geodataframe(path: str) -> gpd.GeoDataFrame:
    """
    Load GeoDataFrame from file

    Args:
        path: Path to file

    Returns:
        GeoDataFrame
    """
    gdf = gpd.read_file(path)
    print(f"Loaded GeoDataFrame with {len(gdf)} features")

    return gdf


def split_data_spatially(
    gdf: gpd.GeoDataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Split data spatially using spatial blocks

    Args:
        gdf: GeoDataFrame to split
        test_size: Proportion for test set
        random_state: Random state

    Returns:
        Training and test GeoDataFrames
    """
    # Get bounds
    minx, miny, maxx, maxy = gdf.total_bounds

    # Create spatial blocks
    np.random.seed(random_state)

    n_blocks_x = 5
    n_blocks_y = 5

    x_edges = np.linspace(minx, maxx, n_blocks_x + 1)
    y_edges = np.linspace(miny, maxy, n_blocks_y + 1)

    # Assign blocks
    gdf = gdf.copy()
    gdf['block_x'] = pd.cut(gdf.geometry.x, bins=x_edges, labels=False)
    gdf['block_y'] = pd.cut(gdf.geometry.y, bins=y_edges, labels=False)
    gdf['block_id'] = gdf['block_x'] * n_blocks_y + gdf['block_y']

    # Randomly select test blocks
    unique_blocks = gdf['block_id'].unique()
    n_test_blocks = int(len(unique_blocks) * test_size)

    test_blocks = np.random.choice(
        unique_blocks,
        size=n_test_blocks,
        replace=False
    )

    # Split data
    train_gdf = gdf[~gdf['block_id'].isin(test_blocks)].copy()
    test_gdf = gdf[gdf['block_id'].isin(test_blocks)].copy()

    # Remove temporary columns
    train_gdf = train_gdf.drop(columns=['block_x', 'block_y', 'block_id'])
    test_gdf = test_gdf.drop(columns=['block_x', 'block_y', 'block_id'])

    print(f"Spatial split: {len(train_gdf)} train, {len(test_gdf)} test")

    return train_gdf, test_gdf


def create_labels_from_fires(
    grid_gdf: gpd.GeoDataFrame,
    fires_gdf: gpd.GeoDataFrame,
    buffer_distance: float = 0.01
) -> gpd.GeoDataFrame:
    """
    Create fire risk labels based on fire occurrence

    Args:
        grid_gdf: Grid cells GeoDataFrame
        fires_gdf: Fire points GeoDataFrame
        buffer_distance: Buffer distance for fire zones

    Returns:
        Grid with labels
    """
    # Spatial join
    joined = gpd.sjoin(
        grid_gdf,
        fires_gdf,
        how='left',
        predicate='intersects'
    )

    # Count fires per cell
    fire_counts = joined.groupby(joined.index).size()
    grid_gdf['fire_count'] = fire_counts
    grid_gdf['fire_count'] = grid_gdf['fire_count'].fillna(0)

    # Create risk labels
    grid_gdf['fire_risk'] = pd.cut(
        grid_gdf['fire_count'],
        bins=[-np.inf, 0, 1, 5, np.inf],
        labels=['no_fire', 'low_risk', 'medium_risk', 'high_risk']
    )

    return grid_gdf


def balance_dataset(
    df: pd.DataFrame,
    target_col: str = 'fire_risk',
    method: str = 'undersample',
    random_state: int = 42
) -> pd.DataFrame:
    """
    Balance dataset using sampling

    Args:
        df: DataFrame to balance
        target_col: Target column
        method: Sampling method ('undersample', 'oversample')
        random_state: Random state

    Returns:
        Balanced DataFrame
    """
    from sklearn.utils import resample

    # Separate majority and minority classes
    class_counts = df[target_col].value_counts()
    minority_class_size = class_counts.min()
    majority_class_size = class_counts.max()

    balanced_dfs = []

    for class_label in class_counts.index:
        class_df = df[df[target_col] == class_label]

        if method == 'undersample':
            # Undersample to minority class size
            sampled_df = resample(
                class_df,
                n_samples=minority_class_size,
                random_state=random_state,
                replace=False
            )
        elif method == 'oversample':
            # Oversample to majority class size
            sampled_df = resample(
                class_df,
                n_samples=majority_class_size,
                random_state=random_state,
                replace=True
            )
        else:
            sampled_df = class_df

        balanced_dfs.append(sampled_df)

    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    print(f"Original size: {len(df)}, Balanced size: {len(balanced_df)}")
    print(f"Class distribution:\n{balanced_df[target_col].value_counts()}")

    return balanced_df


def calculate_metrics_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None
) -> Dict:
    """
    Calculate comprehensive metrics summary

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities

    Returns:
        Dictionary with metrics
    """
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support,
        cohen_kappa_score, matthews_corrcoef
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )

    kappa = cohen_kappa_score(y_true, y_pred)

    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_true, y_pred, average=None)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cohen_kappa': kappa,
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist(),
        'support_per_class': support_per_class.tolist()
    }

    return metrics


def save_predictions(
    predictions: np.ndarray,
    gdf: gpd.GeoDataFrame,
    output_path: str,
    proba: Optional[np.ndarray] = None
):
    """
    Save predictions with spatial data

    Args:
        predictions: Prediction array
        gdf: GeoDataFrame with geometries
        output_path: Output path
        proba: Probability array (optional)
    """
    gdf = gdf.copy()
    gdf['prediction'] = predictions

    if proba is not None:
        for i in range(proba.shape[1]):
            gdf[f'proba_class_{i}'] = proba[:, i]

    # Save as GeoJSON
    save_geodataframe(gdf, output_path, driver='GeoJSON')


def export_results_to_csv(
    metrics: Dict,
    output_path: str
):
    """
    Export metrics to CSV

    Args:
        metrics: Metrics dictionary
        output_path: Output path
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Flatten nested metrics
    flat_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (list, np.ndarray)):
            for i, v in enumerate(value):
                flat_metrics[f'{key}_{i}'] = v
        else:
            flat_metrics[key] = value

    df = pd.DataFrame([flat_metrics])
    df.to_csv(output_path, index=False)

    print(f"Exported results to {output_path}")


def log_experiment(
    experiment_name: str,
    config: Dict,
    metrics: Dict,
    log_path: str = "logs/experiments.json"
):
    """
    Log experiment configuration and results

    Args:
        experiment_name: Name of experiment
        config: Configuration dictionary
        metrics: Metrics dictionary
        log_path: Path to log file
    """
    from datetime import datetime

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    # Load existing logs
    if Path(log_path).exists():
        with open(log_path, 'r') as f:
            logs = json.load(f)
    else:
        logs = []

    # Create new log entry
    log_entry = {
        'experiment_name': experiment_name,
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'metrics': metrics
    }

    logs.append(log_entry)

    # Save logs
    with open(log_path, 'w') as f:
        json.dump(logs, f, indent=2)

    print(f"Logged experiment: {experiment_name}")


if __name__ == "__main__":
    # Demo utilities
    print("Creating project directories...")
    create_project_directories()

    print("\nDemo complete!")
