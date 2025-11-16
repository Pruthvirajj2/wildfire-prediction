"""
Quick Start Script for Wildfire Prediction
Demonstrates basic usage with synthetic data
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import numpy as np
import pandas as pd
from src.models.traditional_ml import create_demo_dataset, WildfireRiskClassifier
from src.feature_engineering.geospatial_features import VegetationIndices, TopographicFeatures
from src.feature_engineering.weather_features import FireWeatherIndices
from src.visualization.visualize import WildfireVisualizer


def main():
    print("=" * 80)
    print("WILDFIRE RISK PREDICTION - QUICK START")
    print("=" * 80)

    # 1. Create demo dataset
    print("\n1. Creating synthetic dataset...")
    df = create_demo_dataset()
    print(f"   Dataset shape: {df.shape}")
    print(f"   Target distribution:\n{df['fire_risk'].value_counts()}")

    # 2. Train model
    print("\n2. Training Random Forest model...")
    classifier = WildfireRiskClassifier(model_type='random_forest', random_state=42)

    X_train, X_test, y_train, y_test = classifier.prepare_data(
        df,
        target_col='fire_risk',
        test_size=0.2
    )

    train_metrics = classifier.train(X_train, y_train, validate=True)
    print(f"   Cross-validation accuracy: {train_metrics['cv_accuracy_mean']:.4f}")

    # 3. Evaluate model
    print("\n3. Evaluating model on test set...")
    test_metrics = classifier.evaluate(X_test, y_test, verbose=False)
    print(f"   Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"   Test F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"   Test ROC AUC: {test_metrics['roc_auc']:.4f}")

    # 4. Feature importance
    print("\n4. Top 10 Most Important Features:")
    importance_df = classifier.get_feature_importance(top_n=10)
    for idx, row in importance_df.iterrows():
        print(f"   {row['feature']:20s}: {row['importance']:.4f}")

    # 5. Demonstrate vegetation indices
    print("\n5. Calculating Vegetation Indices...")
    red = np.random.rand(50, 50) * 0.3
    nir = np.random.rand(50, 50) * 0.6 + 0.3

    veg = VegetationIndices()
    ndvi = veg.calculate_ndvi(red, nir)
    print(f"   NDVI range: {ndvi.min():.3f} to {ndvi.max():.3f}")
    print(f"   NDVI mean: {ndvi.mean():.3f}")

    # 6. Demonstrate topographic features
    print("\n6. Calculating Topographic Features...")
    x, y = np.meshgrid(np.arange(50), np.arange(50))
    dem = np.random.rand(50, 50) * 500 + 50 * np.sin(x / 5) + 50 * np.cos(y / 5)

    topo = TopographicFeatures()
    slope = topo.calculate_slope(dem, cell_size=30)
    print(f"   Slope range: {slope.min():.2f} to {slope.max():.2f} degrees")
    print(f"   Mean slope: {slope.mean():.2f} degrees")

    # 7. Demonstrate fire weather indices
    print("\n7. Calculating Fire Weather Index...")
    fire_weather = FireWeatherIndices()
    fwi_components = fire_weather.calculate_fwi_components(
        temp=30,
        rh=25,
        wind=25,
        rain=0,
        month=7
    )

    print("   Canadian FWI Components:")
    for key, value in fwi_components.items():
        print(f"   {key.upper():6s}: {value:6.1f}")

    # 8. Save model
    print("\n8. Saving model...")
    model_path = "models/quickstart_model.pkl"
    classifier.save_model(model_path)
    print(f"   Model saved to {model_path}")

    print("\n" + "=" * 80)
    print("QUICK START COMPLETE!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Get NASA FIRMS API key from: https://firms.modaps.eosdis.nasa.gov/api/")
    print("  2. Update config/config.yaml with your API key")
    print("  3. Run the full pipeline: python main.py --config config/config.yaml")
    print("  4. Explore the Jupyter notebook: notebooks/01_wildfire_prediction_demo.ipynb")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()
