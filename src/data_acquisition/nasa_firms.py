"""
NASA FIRMS Data Acquisition Module
Fetches active fire data from NASA's Fire Information for Resource Management System
"""

import requests
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from typing import Optional, Tuple, List
import time
from pathlib import Path
import yaml


class NASAFIRMSDownloader:
    """Download and process NASA FIRMS fire data"""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize FIRMS downloader

        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.map_key = self.config['data_sources']['nasa_firms']['map_key']
        self.base_url = self.config['data_sources']['nasa_firms']['url']
        self.source = self.config['data_sources']['nasa_firms']['source']

    def download_fires(
        self,
        bbox: Tuple[float, float, float, float],
        start_date: str,
        end_date: Optional[str] = None,
        day_range: int = 10
    ) -> pd.DataFrame:
        """
        Download fire data for a bounding box and date range

        Args:
            bbox: Bounding box (min_lon, min_lat, max_lon, max_lat)
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format (optional)
            day_range: Number of days to fetch if end_date not provided

        Returns:
            DataFrame containing fire detections
        """
        if self.map_key == "YOUR_NASA_FIRMS_MAP_KEY":
            print("Warning: Please set your NASA FIRMS MAP KEY in config.yaml")
            print("Get your key from: https://firms.modaps.eosdis.nasa.gov/api/")
            return pd.DataFrame()

        # Format bounding box
        bbox_str = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"

        # Construct URL
        url = f"{self.base_url}/{self.map_key}/{self.source}/{bbox_str}/{day_range}"

        print(f"Downloading fire data from NASA FIRMS...")
        print(f"URL: {url}")

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            # Parse CSV
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))

            if len(df) > 0:
                # Convert to datetime
                df['acq_date'] = pd.to_datetime(df['acq_date'])

                # Filter by date range if end_date provided
                if end_date:
                    end_dt = pd.to_datetime(end_date)
                    df = df[df['acq_date'] <= end_dt]

                print(f"Downloaded {len(df)} fire detections")
            else:
                print("No fire detections found for the specified area and time")

            return df

        except requests.exceptions.RequestException as e:
            print(f"Error downloading data: {e}")
            return pd.DataFrame()

    def download_historical_data(
        self,
        bbox: Tuple[float, float, float, float],
        start_date: str,
        end_date: str,
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Download historical fire data in chunks (NASA FIRMS limits to 10 days per request)

        Args:
            bbox: Bounding box (min_lon, min_lat, max_lon, max_lat)
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            output_path: Path to save the data

        Returns:
            Combined DataFrame with all fire detections
        """
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")

        all_fires = []
        current_date = start_dt

        while current_date < end_dt:
            # Download 10 days at a time
            next_date = min(current_date + timedelta(days=10), end_dt)

            print(f"\nFetching data from {current_date.date()} to {next_date.date()}")

            df = self.download_fires(
                bbox=bbox,
                start_date=current_date.strftime("%Y-%m-%d"),
                day_range=10
            )

            if len(df) > 0:
                all_fires.append(df)

            current_date = next_date
            time.sleep(1)  # Be nice to the API

        if all_fires:
            combined_df = pd.concat(all_fires, ignore_index=True)
            combined_df = combined_df.drop_duplicates()

            # Sort by date
            combined_df = combined_df.sort_values('acq_date')

            print(f"\nTotal fire detections: {len(combined_df)}")

            # Save if output path provided
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                combined_df.to_csv(output_path, index=False)
                print(f"Saved to {output_path}")

            return combined_df
        else:
            return pd.DataFrame()

    def fires_to_geodataframe(self, df: pd.DataFrame) -> gpd.GeoDataFrame:
        """
        Convert fires DataFrame to GeoDataFrame

        Args:
            df: DataFrame with fire detections

        Returns:
            GeoDataFrame with point geometries
        """
        if len(df) == 0:
            return gpd.GeoDataFrame()

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df.longitude, df.latitude),
            crs="EPSG:4326"
        )

        return gdf

    def aggregate_fires_to_grid(
        self,
        gdf: gpd.GeoDataFrame,
        cell_size: float = 0.1
    ) -> gpd.GeoDataFrame:
        """
        Aggregate fire points to a regular grid

        Args:
            gdf: GeoDataFrame with fire points
            cell_size: Grid cell size in degrees

        Returns:
            GeoDataFrame with gridded fire counts
        """
        if len(gdf) == 0:
            return gpd.GeoDataFrame()

        # Create grid bounds
        minx, miny, maxx, maxy = gdf.total_bounds

        # Generate grid cells
        from shapely.geometry import box
        import numpy as np

        x_coords = np.arange(minx, maxx, cell_size)
        y_coords = np.arange(miny, maxy, cell_size)

        cells = []
        for x in x_coords:
            for y in y_coords:
                cells.append(box(x, y, x + cell_size, y + cell_size))

        grid = gpd.GeoDataFrame({'geometry': cells}, crs=gdf.crs)

        # Spatial join to count fires per cell
        joined = gpd.sjoin(grid, gdf, how='left', predicate='contains')

        # Count fires per cell
        fire_counts = joined.groupby(joined.index).size()
        grid['fire_count'] = fire_counts
        grid['fire_count'] = grid['fire_count'].fillna(0).astype(int)

        # Filter to cells with fires
        grid_with_fires = grid[grid['fire_count'] > 0].copy()

        return grid_with_fires


def main():
    """Example usage"""
    downloader = NASAFIRMSDownloader()

    # Example: Download fires for California in last 10 days
    bbox = (-124.5, 32.5, -114.0, 42.0)  # California approximate bbox

    df = downloader.download_fires(bbox=bbox, start_date="2024-01-01", day_range=10)

    if len(df) > 0:
        print("\nSample data:")
        print(df.head())

        # Convert to GeoDataFrame
        gdf = downloader.fires_to_geodataframe(df)
        print(f"\nCreated GeoDataFrame with {len(gdf)} fire points")


if __name__ == "__main__":
    main()
