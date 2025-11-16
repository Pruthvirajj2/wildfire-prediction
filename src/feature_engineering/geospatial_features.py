"""
Geospatial Feature Engineering Module
Calculate vegetation indices, topographic features, and other spatial features
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class VegetationIndices:
    """Calculate vegetation indices from satellite imagery"""

    @staticmethod
    def calculate_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate Normalized Difference Vegetation Index (NDVI)
        NDVI = (NIR - Red) / (NIR + Red)

        Args:
            red: Red band values
            nir: Near-infrared band values

        Returns:
            NDVI values (-1 to 1)
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            ndvi = (nir - red) / (nir + red)
            ndvi = np.where(np.isfinite(ndvi), ndvi, 0)

        return ndvi

    @staticmethod
    def calculate_evi(
        red: np.ndarray,
        nir: np.ndarray,
        blue: np.ndarray,
        G: float = 2.5,
        C1: float = 6.0,
        C2: float = 7.5,
        L: float = 1.0
    ) -> np.ndarray:
        """
        Calculate Enhanced Vegetation Index (EVI)
        EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)

        Args:
            red: Red band values
            nir: Near-infrared band values
            blue: Blue band values
            G, C1, C2, L: EVI coefficients

        Returns:
            EVI values
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            evi = G * (nir - red) / (nir + C1 * red - C2 * blue + L)
            evi = np.where(np.isfinite(evi), evi, 0)

        return evi

    @staticmethod
    def calculate_nbr(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
        """
        Calculate Normalized Burn Ratio (NBR)
        NBR = (NIR - SWIR) / (NIR + SWIR)

        Args:
            nir: Near-infrared band values
            swir: Shortwave infrared band values

        Returns:
            NBR values
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            nbr = (nir - swir) / (nir + swir)
            nbr = np.where(np.isfinite(nbr), nbr, 0)

        return nbr

    @staticmethod
    def calculate_savi(
        red: np.ndarray,
        nir: np.ndarray,
        L: float = 0.5
    ) -> np.ndarray:
        """
        Calculate Soil Adjusted Vegetation Index (SAVI)
        SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

        Args:
            red: Red band values
            nir: Near-infrared band values
            L: Soil brightness correction factor (0-1)

        Returns:
            SAVI values
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            savi = ((nir - red) / (nir + red + L)) * (1 + L)
            savi = np.where(np.isfinite(savi), savi, 0)

        return savi


class TopographicFeatures:
    """Calculate topographic features from elevation data"""

    @staticmethod
    def calculate_slope(dem: np.ndarray, cell_size: float = 30.0) -> np.ndarray:
        """
        Calculate slope from DEM using Horn's method

        Args:
            dem: Digital Elevation Model array
            cell_size: Cell size in meters

        Returns:
            Slope in degrees
        """
        # Calculate gradient
        dy, dx = np.gradient(dem, cell_size)

        # Calculate slope
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        slope_degrees = np.degrees(slope)

        return slope_degrees

    @staticmethod
    def calculate_aspect(dem: np.ndarray, cell_size: float = 30.0) -> np.ndarray:
        """
        Calculate aspect from DEM

        Args:
            dem: Digital Elevation Model array
            cell_size: Cell size in meters

        Returns:
            Aspect in degrees (0-360)
        """
        dy, dx = np.gradient(dem, cell_size)

        aspect = np.arctan2(-dy, dx)
        aspect_degrees = np.degrees(aspect)

        # Convert to 0-360 range
        aspect_degrees = np.where(aspect_degrees < 0, 360 + aspect_degrees, aspect_degrees)

        return aspect_degrees

    @staticmethod
    def calculate_tpi(dem: np.ndarray, window_size: int = 3) -> np.ndarray:
        """
        Calculate Topographic Position Index (TPI)
        TPI = elevation - mean(neighborhood elevation)

        Args:
            dem: Digital Elevation Model array
            window_size: Window size for neighborhood calculation

        Returns:
            TPI values
        """
        from scipy.ndimage import uniform_filter

        # Calculate mean of neighborhood
        mean_elevation = uniform_filter(dem, size=window_size, mode='constant')

        # TPI is difference from mean
        tpi = dem - mean_elevation

        return tpi

    @staticmethod
    def calculate_roughness(dem: np.ndarray) -> np.ndarray:
        """
        Calculate terrain roughness

        Args:
            dem: Digital Elevation Model array

        Returns:
            Roughness values
        """
        from scipy.ndimage import maximum_filter, minimum_filter

        max_elev = maximum_filter(dem, size=3)
        min_elev = minimum_filter(dem, size=3)

        roughness = max_elev - min_elev

        return roughness


class FeatureExtractor:
    """Extract features for point locations from raster data"""

    def __init__(self):
        self.veg_indices = VegetationIndices()
        self.topo_features = TopographicFeatures()

    def extract_raster_values_at_points(
        self,
        gdf: gpd.GeoDataFrame,
        raster_data: np.ndarray,
        transform: rasterio.Affine,
        feature_name: str
    ) -> gpd.GeoDataFrame:
        """
        Extract raster values at point locations

        Args:
            gdf: GeoDataFrame with point geometries
            raster_data: Raster array
            transform: Raster transform
            feature_name: Name for the extracted feature

        Returns:
            GeoDataFrame with extracted values
        """
        values = []

        for geom in gdf.geometry:
            # Get pixel coordinates
            row, col = rasterio.transform.rowcol(transform, geom.x, geom.y)

            # Handle out of bounds
            try:
                if 0 <= row < raster_data.shape[0] and 0 <= col < raster_data.shape[1]:
                    value = raster_data[row, col]
                else:
                    value = np.nan
            except IndexError:
                value = np.nan

            values.append(value)

        gdf[feature_name] = values

        return gdf

    def create_sample_grid(
        self,
        bbox: Tuple[float, float, float, float],
        grid_size: float = 0.01,
        crs: str = "EPSG:4326"
    ) -> gpd.GeoDataFrame:
        """
        Create a regular grid of sample points

        Args:
            bbox: Bounding box (minx, miny, maxx, maxy)
            grid_size: Grid spacing in degrees
            crs: Coordinate reference system

        Returns:
            GeoDataFrame with grid points
        """
        from shapely.geometry import Point

        minx, miny, maxx, maxy = bbox

        x_coords = np.arange(minx, maxx, grid_size)
        y_coords = np.arange(miny, maxy, grid_size)

        points = []
        for x in x_coords:
            for y in y_coords:
                points.append(Point(x, y))

        gdf = gpd.GeoDataFrame({'geometry': points}, crs=crs)

        return gdf

    def add_temporal_features(self, df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
        """
        Add temporal features

        Args:
            df: DataFrame with date column
            date_column: Name of date column

        Returns:
            DataFrame with temporal features
        """
        df = df.copy()

        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            df[date_column] = pd.to_datetime(df[date_column])

        # Extract temporal features
        df['year'] = df[date_column].dt.year
        df['month'] = df[date_column].dt.month
        df['day'] = df[date_column].dt.day
        df['day_of_year'] = df[date_column].dt.dayofyear
        df['week_of_year'] = df[date_column].dt.isocalendar().week

        # Season
        df['season'] = df['month'].apply(self._get_season)

        # Cyclical encoding for temporal features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

        return df

    @staticmethod
    def _get_season(month: int) -> str:
        """Get season from month"""
        if month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        elif month in [6, 7, 8]:
            return 'summer'
        else:
            return 'fall'

    def calculate_distance_to_features(
        self,
        gdf: gpd.GeoDataFrame,
        feature_gdf: gpd.GeoDataFrame,
        feature_name: str
    ) -> gpd.GeoDataFrame:
        """
        Calculate distance to nearest feature (e.g., roads, water bodies)

        Args:
            gdf: GeoDataFrame with points
            feature_gdf: GeoDataFrame with features
            feature_name: Name for distance column

        Returns:
            GeoDataFrame with distance feature
        """
        # Ensure same CRS
        if gdf.crs != feature_gdf.crs:
            feature_gdf = feature_gdf.to_crs(gdf.crs)

        # Calculate distances
        distances = gdf.geometry.apply(
            lambda x: feature_gdf.geometry.distance(x).min()
        )

        gdf[f'dist_to_{feature_name}'] = distances

        return gdf


def create_synthetic_features_demo():
    """Create synthetic features for demonstration"""

    # Create sample DEM
    dem = np.random.rand(100, 100) * 1000

    # Add some terrain features
    x, y = np.meshgrid(np.arange(100), np.arange(100))
    dem = dem + 100 * np.sin(x / 10) + 100 * np.cos(y / 10)

    topo = TopographicFeatures()

    # Calculate features
    slope = topo.calculate_slope(dem, cell_size=30)
    aspect = topo.calculate_aspect(dem, cell_size=30)
    tpi = topo.calculate_tpi(dem, window_size=5)

    print("Sample Topographic Features:")
    print(f"Slope range: {slope.min():.2f} - {slope.max():.2f} degrees")
    print(f"TPI range: {tpi.min():.2f} - {tpi.max():.2f}")

    # Sample vegetation indices
    red = np.random.rand(100, 100) * 0.3
    nir = np.random.rand(100, 100) * 0.6 + 0.3

    veg = VegetationIndices()
    ndvi = veg.calculate_ndvi(red, nir)

    print(f"\nNDVI range: {ndvi.min():.2f} - {ndvi.max():.2f}")


if __name__ == "__main__":
    create_synthetic_features_demo()
