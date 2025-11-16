# Wildfire Risk Prediction and Spread Modeling

A comprehensive machine learning and deep learning system for predicting wildfire risk using satellite imagery, geospatial features, weather data, and fire history.

## Features

- **Data Acquisition**: Automated download of fire data from NASA FIRMS (Fire Information for Resource Management System)
- **Geospatial Feature Engineering**:
  - Vegetation indices (NDVI, EVI, NBR, SAVI)
  - Topographic features (elevation, slope, aspect, TPI)
  - Spatial features and distance calculations
- **Weather and Climate Features**:
  - Drought indices (SPI, KBDI, VPD)
  - Fire weather indices (Canadian FWI, Fosberg Index)
  - Fuel moisture content estimation
- **Machine Learning Models**:
  - Random Forest, XGBoost, Gradient Boosting
  - Automatic feature importance analysis
  - Cross-validation and hyperparameter tuning
- **Deep Learning Models**:
  - CNN models for satellite imagery classification
  - Multimodal models combining imagery and tabular data
  - LSTM models for temporal pattern analysis
  - Transfer learning with pretrained models (ResNet50)
- **Visualization**:
  - Interactive fire maps using Folium
  - Risk heatmaps and spatial visualizations
  - Model evaluation plots (confusion matrix, ROC curves)
  - Feature importance visualizations

## Project Structure

```
wildfire_prediction/
├── config/
│   └── config.yaml              # Configuration file
├── data/
│   ├── raw/                     # Raw data from NASA FIRMS
│   ├── processed/               # Processed features and labels
│   └── external/                # External datasets
├── models/                      # Saved models
├── notebooks/
│   └── 01_wildfire_prediction_demo.ipynb  # Demo notebook
├── results/
│   ├── figures/                 # Visualizations
│   └── predictions/             # Prediction outputs
├── src/
│   ├── data_acquisition/
│   │   └── nasa_firms.py        # NASA FIRMS data download
│   ├── feature_engineering/
│   │   ├── geospatial_features.py  # Vegetation & topography
│   │   └── weather_features.py     # Weather & drought indices
│   ├── models/
│   │   ├── traditional_ml.py    # Random Forest, XGBoost
│   │   └── deep_learning.py     # CNN, LSTM models
│   ├── visualization/
│   │   └── visualize.py         # Plotting and mapping
│   └── utils/
│       └── data_utils.py        # Helper functions
├── main.py                      # Main pipeline script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.9 or higher
- GDAL (for geospatial operations)
- CUDA (optional, for GPU acceleration)

### Setup

1. Clone the repository:
```bash
cd wildfire_prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure NASA FIRMS API:
   - Get your MAP KEY from [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/)
   - Update `config/config.yaml` with your API key

## Quick Start

### Using the Pipeline

Run the complete pipeline:

```bash
python main.py --config config/config.yaml --step all
```

Run individual steps:

```bash
# Download fire data
python main.py --step download

# Engineer features
python main.py --step features

# Train model
python main.py --step train

# Generate predictions
python main.py --step predict

# Visualize results
python main.py --step visualize
```

### Using the Jupyter Notebook

Launch Jupyter:

```bash
jupyter lab
```

Open `notebooks/01_wildfire_prediction_demo.ipynb` for an interactive demonstration.

### Using Individual Modules

```python
# Download fire data
from src.data_acquisition.nasa_firms import NASAFIRMSDownloader

downloader = NASAFIRMSDownloader()
fires_df = downloader.download_fires(
    bbox=(-124.5, 32.5, -114.0, 42.0),  # California
    start_date='2024-01-01',
    day_range=10
)

# Calculate vegetation indices
from src.feature_engineering.geospatial_features import VegetationIndices

veg = VegetationIndices()
ndvi = veg.calculate_ndvi(red_band, nir_band)

# Train model
from src.models.traditional_ml import WildfireRiskClassifier

classifier = WildfireRiskClassifier(model_type='random_forest')
X_train, X_test, y_train, y_test = classifier.prepare_data(df, target_col='fire_risk')
classifier.train(X_train, y_train)
metrics = classifier.evaluate(X_test, y_test)
```

## Data Sources

### NASA FIRMS
- **Source**: [Fire Information for Resource Management System](https://firms.modaps.eosdis.nasa.gov/)
- **Data**: Near real-time and historical active fire detections
- **Sensors**: MODIS, VIIRS

### Recommended Additional Data Sources

1. **Satellite Imagery**:
   - Landsat 8/9 (USGS Earth Explorer)
   - Sentinel-2 (Copernicus Open Access Hub)
   - MODIS (NASA Earth Data)

2. **Topography**:
   - SRTM DEM (Shuttle Radar Topography Mission)
   - ASTER GDEM
   - National Elevation Dataset (NED)

3. **Weather Data**:
   - ERA5 Reanalysis (Copernicus Climate Data Store)
   - PRISM Climate Group
   - NOAA Climate Data Online

4. **Wildfire Risk Data**:
   - [US Forest Service Wildfire Risk to Communities](https://wildfirerisk.org/)
   - [Fireshed Registry](https://fireshedregistry.org/)

## Configuration

Edit `config/config.yaml` to customize:

- Study area (bounding box, CRS)
- Date range for analysis
- Feature engineering parameters
- Model hyperparameters
- Output paths

Example configuration:

```yaml
study_area:
  name: "California"
  bbox:
    min_lon: -124.5
    max_lon: -114.0
    min_lat: 32.5
    max_lat: 42.0

features:
  vegetation: ["NDVI", "EVI", "NBR"]
  topography: ["elevation", "slope", "aspect"]
  weather: ["temperature", "humidity", "wind_speed", "drought_index"]

models:
  random_forest:
    n_estimators: 200
    max_depth: 20
    class_weight: "balanced"
```

## Model Performance

The models are evaluated using:
- Accuracy
- Precision, Recall, F1-Score
- ROC AUC
- Confusion Matrix
- Feature Importance

Example results on synthetic data:
```
Accuracy: 0.85
Precision: 0.83
Recall: 0.82
F1-Score: 0.82
ROC AUC: 0.91
```

## Key Algorithms

### Vegetation Indices

- **NDVI** (Normalized Difference Vegetation Index): (NIR - Red) / (NIR + Red)
- **EVI** (Enhanced Vegetation Index): More sensitive to high biomass regions
- **NBR** (Normalized Burn Ratio): For detecting burned areas

### Fire Weather Indices

- **Canadian FWI System**: Comprehensive fire danger rating system
  - FFMC: Fine Fuel Moisture Code
  - DMC: Duff Moisture Code
  - DC: Drought Code
  - ISI: Initial Spread Index
  - BUI: Buildup Index
  - FWI: Fire Weather Index

- **Fosberg Fire Weather Index**: Simplified fire danger metric

### Drought Indices

- **SPI** (Standardized Precipitation Index): Precipitation deficit
- **KBDI** (Keetch-Byram Drought Index): Soil moisture deficit
- **VPD** (Vapor Pressure Deficit): Atmospheric drying power

## Advanced Features

### Deep Learning

Train a CNN model for satellite imagery:

```python
from src.models.deep_learning import WildfireCNN, WildfireModelTrainer

model = WildfireCNN(num_classes=4, input_channels=3)
trainer = WildfireModelTrainer(model, device='cuda')
history = trainer.train(train_loader, val_loader, epochs=50)
```

### Multimodal Learning

Combine satellite imagery with tabular features:

```python
from src.models.deep_learning import MultimodalWildfireModel

model = MultimodalWildfireModel(
    num_classes=4,
    image_channels=3,
    tabular_features=20
)
```

### Temporal Modeling

Use LSTM for time series prediction:

```python
from src.models.deep_learning import WildfireLSTM

model = WildfireLSTM(
    input_size=20,
    hidden_size=128,
    num_layers=2,
    num_classes=4
)
```

## Visualization

### Interactive Maps

```python
from src.visualization.visualize import WildfireVisualizer

viz = WildfireVisualizer()

# Create interactive fire map
interactive_map = viz.create_interactive_fire_map(
    fires_gdf,
    save_path='results/fire_map.html'
)

# Plot risk heatmap
viz.plot_risk_heatmap(
    predictions_gdf,
    risk_col='predicted_risk',
    save_path='results/risk_map.png'
)
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Citations

If you use this project in your research, please cite:

```bibtex
@software{wildfire_prediction,
  title = {Wildfire Risk Prediction and Spread Modeling},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/wildfire_prediction}
}
```

### Data Sources

- NASA FIRMS: [https://firms.modaps.eosdis.nasa.gov/](https://firms.modaps.eosdis.nasa.gov/)
- US Forest Service Wildfire Risk: [https://wildfirerisk.org/](https://wildfirerisk.org/)

## Support

For questions or issues:
- Open an issue on GitHub
- Contact: your.email@example.com

## Acknowledgments

- NASA FIRMS for providing fire detection data
- US Forest Service for wildfire risk datasets
- Open-source geospatial community (GDAL, GeoPandas, Rasterio)
- PyTorch and scikit-learn communities

## Roadmap

- [ ] Integration with Google Earth Engine
- [ ] Real-time prediction API
- [ ] Web dashboard for visualization
- [ ] Support for additional satellite sensors
- [ ] Wildfire spread modeling
- [ ] Smoke dispersion modeling
- [ ] Economic impact assessment

## Version History

- **v1.0.0** (2024): Initial release
  - NASA FIRMS data acquisition
  - Geospatial feature engineering
  - Traditional ML models
  - Deep learning models
  - Visualization tools

---

**Built with ❤️ for wildfire research and prevention**
# wildfire-prediction
