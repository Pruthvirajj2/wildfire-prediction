"""
Main Pipeline for Wildfire Risk Prediction
End-to-end workflow from data acquisition to prediction
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

import argparse
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd

from src.data_acquisition.nasa_firms import NASAFIRMSDownloader
from src.feature_engineering.geospatial_features import FeatureExtractor
from src.feature_engineering.weather_features import WeatherFeatureEngineer
from src.models.traditional_ml import WildfireRiskClassifier
from src.visualization.visualize import WildfireVisualizer
from src.utils.data_utils import (
    load_config, save_geodataframe, create_labels_from_fires,
    split_data_spatially, save_predictions, log_experiment
)


class WildfirePredictionPipeline:
    """Complete wildfire risk prediction pipeline"""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize pipeline

        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.downloader = NASAFIRMSDownloader(config_path)
        self.feature_extractor = FeatureExtractor()
        self.weather_engineer = WeatherFeatureEngineer()
        self.visualizer = WildfireVisualizer()
        self.model = None

    def step1_download_fire_data(self):
        """Step 1: Download historical fire data"""

        print("=" * 80)
        print("STEP 1: Downloading Fire Data from NASA FIRMS")
        print("=" * 80)

        bbox = (
            self.config['study_area']['bbox']['min_lon'],
            self.config['study_area']['bbox']['min_lat'],
            self.config['study_area']['bbox']['max_lon'],
            self.config['study_area']['bbox']['max_lat']
        )

        fires_df = self.downloader.download_historical_data(
            bbox=bbox,
            start_date=self.config['date_range']['start_date'],
            end_date=self.config['date_range']['end_date'],
            output_path=f"{self.config['paths']['raw_data']}/fires.csv"
        )

        # Convert to GeoDataFrame
        fires_gdf = self.downloader.fires_to_geodataframe(fires_df)

        # Save
        save_path = f"{self.config['paths']['processed_data']}/fires.geojson"
        save_geodataframe(fires_gdf, save_path)

        print(f"\nDownloaded {len(fires_gdf)} fire detections")

        return fires_gdf

    def step2_create_study_grid(self, fires_gdf: gpd.GeoDataFrame):
        """Step 2: Create study area grid"""

        print("\n" + "=" * 80)
        print("STEP 2: Creating Study Area Grid")
        print("=" * 80)

        bbox = fires_gdf.total_bounds

        # Create grid
        grid_gdf = self.feature_extractor.create_sample_grid(
            bbox=tuple(bbox),
            grid_size=0.05,  # ~5km
            crs=fires_gdf.crs
        )

        # Create labels based on fire occurrence
        grid_gdf = create_labels_from_fires(grid_gdf, fires_gdf)

        print(f"\nCreated grid with {len(grid_gdf)} cells")
        print(f"Risk distribution:\n{grid_gdf['fire_risk'].value_counts()}")

        # Save
        save_path = f"{self.config['paths']['processed_data']}/study_grid.geojson"
        save_geodataframe(grid_gdf, save_path)

        return grid_gdf

    def step3_engineer_features(self, grid_gdf: gpd.GeoDataFrame):
        """Step 3: Engineer features"""

        print("\n" + "=" * 80)
        print("STEP 3: Engineering Features")
        print("=" * 80)

        # NOTE: In a real implementation, you would load actual satellite data,
        # DEM, and weather data. Here we'll create synthetic features for demonstration.

        print("Creating synthetic features (replace with actual data in production)...")

        # Synthetic topographic features
        grid_gdf['elevation'] = np.random.uniform(0, 2000, len(grid_gdf))
        grid_gdf['slope'] = np.random.uniform(0, 45, len(grid_gdf))
        grid_gdf['aspect'] = np.random.uniform(0, 360, len(grid_gdf))

        # Synthetic vegetation indices
        grid_gdf['ndvi'] = np.random.uniform(-0.2, 0.8, len(grid_gdf))
        grid_gdf['evi'] = np.random.uniform(-0.1, 0.9, len(grid_gdf))

        # Synthetic weather features
        grid_gdf['temperature'] = np.random.normal(25, 10, len(grid_gdf))
        grid_gdf['humidity'] = np.random.uniform(20, 80, len(grid_gdf))
        grid_gdf['wind_speed'] = np.random.exponential(15, len(grid_gdf))
        grid_gdf['precipitation'] = np.random.exponential(5, len(grid_gdf))
        grid_gdf['vpd'] = np.random.uniform(0, 5, len(grid_gdf))
        grid_gdf['drought_index'] = np.random.uniform(0, 200, len(grid_gdf))

        # Temporal features
        grid_gdf['month'] = np.random.randint(1, 13, len(grid_gdf))
        grid_gdf['day_of_year'] = np.random.randint(1, 366, len(grid_gdf))

        # Distance features
        grid_gdf['dist_to_road'] = np.random.exponential(1000, len(grid_gdf))
        grid_gdf['dist_to_water'] = np.random.exponential(500, len(grid_gdf))

        print(f"\nEngineered {len(grid_gdf.columns) - 3} features")  # -3 for geometry, fire_count, fire_risk

        # Save
        save_path = f"{self.config['paths']['processed_data']}/features.geojson"
        save_geodataframe(grid_gdf, save_path)

        return grid_gdf

    def step4_train_model(self, grid_gdf: gpd.GeoDataFrame):
        """Step 4: Train prediction model"""

        print("\n" + "=" * 80)
        print("STEP 4: Training Prediction Model")
        print("=" * 80)

        # Convert to DataFrame
        df = pd.DataFrame(grid_gdf.drop(columns='geometry'))

        # Feature columns (exclude target and count)
        feature_cols = [col for col in df.columns if col not in ['fire_risk', 'fire_count']]

        # Initialize model
        self.model = WildfireRiskClassifier(
            model_type=self.config['models']['classification'].get('model_type', 'random_forest'),
            random_state=self.config['training']['random_state']
        )

        # Prepare data
        X_train, X_test, y_train, y_test = self.model.prepare_data(
            df,
            target_col='fire_risk',
            feature_cols=feature_cols,
            test_size=self.config['training']['test_size']
        )

        # Train
        train_metrics = self.model.train(X_train, y_train, validate=True)

        # Evaluate
        test_metrics = self.model.evaluate(X_test, y_test, verbose=True)

        # Feature importance
        print("\nTop 10 Most Important Features:")
        importance_df = self.model.get_feature_importance(top_n=10)
        print(importance_df)

        # Save model
        model_path = f"{self.config['paths']['models']}/wildfire_model.pkl"
        self.model.save_model(model_path)

        # Save feature importance plot
        self.visualizer.plot_feature_importance(
            importance_df,
            save_path=f"{self.config['paths']['results']}/figures/feature_importance.png"
        )

        return test_metrics

    def step5_generate_predictions(self, grid_gdf: gpd.GeoDataFrame):
        """Step 5: Generate risk predictions"""

        print("\n" + "=" * 80)
        print("STEP 5: Generating Risk Predictions")
        print("=" * 80)

        if self.model is None:
            print("Loading model...")
            self.model = WildfireRiskClassifier()
            self.model.load_model(f"{self.config['paths']['models']}/wildfire_model.pkl")

        # Prepare features
        df = pd.DataFrame(grid_gdf.drop(columns='geometry'))
        feature_cols = [col for col in df.columns if col not in ['fire_risk', 'fire_count']]
        X = df[feature_cols].fillna(df[feature_cols].median()).values

        # Predict
        predictions = self.model.predict_risk(X, return_proba=False)
        probabilities = self.model.predict_risk(X, return_proba=True)

        # Add to GeoDataFrame
        grid_gdf['predicted_risk'] = predictions
        for i, class_name in enumerate(self.model.label_encoder.classes_):
            grid_gdf[f'prob_{class_name}'] = probabilities[:, i]

        print(f"\nPrediction distribution:")
        print(grid_gdf['predicted_risk'].value_counts())

        # Save predictions
        save_path = f"{self.config['paths']['results']}/predictions/risk_predictions.geojson"
        save_geodataframe(grid_gdf, save_path)

        return grid_gdf

    def step6_visualize_results(self, grid_gdf: gpd.GeoDataFrame):
        """Step 6: Visualize results"""

        print("\n" + "=" * 80)
        print("STEP 6: Visualizing Results")
        print("=" * 80)

        # Risk map
        print("Creating risk heatmap...")
        self.visualizer.plot_risk_heatmap(
            grid_gdf,
            risk_col='predicted_risk',
            title='Wildfire Risk Prediction Map',
            save_path=f"{self.config['paths']['results']}/figures/risk_map.png"
        )

        # Interactive map
        print("Creating interactive map...")
        interactive_map = self.visualizer.create_interactive_fire_map(
            grid_gdf[grid_gdf['fire_count'] > 0],
            save_path=f"{self.config['paths']['results']}/figures/interactive_map.html"
        )

        print("\nVisualization complete!")

    def run_pipeline(self):
        """Run complete pipeline"""

        print("\n" + "=" * 80)
        print("WILDFIRE RISK PREDICTION PIPELINE")
        print("=" * 80)

        try:
            # Step 1: Download fire data
            fires_gdf = self.step1_download_fire_data()

            # Step 2: Create study grid
            grid_gdf = self.step2_create_study_grid(fires_gdf)

            # Step 3: Engineer features
            grid_gdf = self.step3_engineer_features(grid_gdf)

            # Step 4: Train model
            metrics = self.step4_train_model(grid_gdf)

            # Step 5: Generate predictions
            grid_gdf = self.step5_generate_predictions(grid_gdf)

            # Step 6: Visualize results
            self.step6_visualize_results(grid_gdf)

            # Log experiment
            log_experiment(
                experiment_name=f"wildfire_prediction_{self.config['study_area']['name']}",
                config=self.config,
                metrics=metrics
            )

            print("\n" + "=" * 80)
            print("PIPELINE COMPLETE!")
            print("=" * 80)

        except Exception as e:
            print(f"\nError in pipeline: {e}")
            raise


def main():
    """Main entry point"""

    parser = argparse.ArgumentParser(description='Wildfire Risk Prediction Pipeline')
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--step',
        type=str,
        choices=['all', 'download', 'features', 'train', 'predict', 'visualize'],
        default='all',
        help='Pipeline step to run'
    )

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = WildfirePredictionPipeline(args.config)

    # Run pipeline
    if args.step == 'all':
        pipeline.run_pipeline()
    else:
        print(f"Running step: {args.step}")
        # Individual steps can be implemented here


if __name__ == "__main__":
    main()
