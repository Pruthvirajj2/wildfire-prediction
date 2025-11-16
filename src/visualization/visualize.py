"""
Visualization Module for Wildfire Risk Prediction
Interactive maps, charts, and model evaluation visualizations
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium import plugins
from typing import Optional, Tuple, List
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class WildfireVisualizer:
    """Visualization tools for wildfire risk prediction"""

    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer

        Args:
            figsize: Default figure size
        """
        self.figsize = figsize

    def plot_fire_locations(
        self,
        gdf: gpd.GeoDataFrame,
        title: str = "Fire Locations",
        save_path: Optional[str] = None
    ):
        """
        Plot fire locations on a map

        Args:
            gdf: GeoDataFrame with fire points
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        gdf.plot(ax=ax, color='red', markersize=5, alpha=0.6)

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def create_interactive_fire_map(
        self,
        gdf: gpd.GeoDataFrame,
        date_col: Optional[str] = None,
        save_path: Optional[str] = None
    ) -> folium.Map:
        """
        Create interactive fire map using Folium

        Args:
            gdf: GeoDataFrame with fire points
            date_col: Date column for time series visualization
            save_path: Path to save HTML map

        Returns:
            Folium map object
        """
        # Calculate center
        center_lat = gdf.geometry.y.mean()
        center_lon = gdf.geometry.x.mean()

        # Create map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=7,
            tiles='OpenStreetMap'
        )

        # Add different tile layers
        folium.TileLayer('Stamen Terrain').add_to(m)
        folium.TileLayer('CartoDB positron').add_to(m)

        # Add fire points
        fire_cluster = plugins.MarkerCluster().add_to(m)

        for idx, row in gdf.iterrows():
            popup_text = f"Fire Detection<br>"
            if date_col and date_col in row:
                popup_text += f"Date: {row[date_col]}<br>"
            popup_text += f"Lat: {row.geometry.y:.4f}<br>Lon: {row.geometry.x:.4f}"

            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=3,
                popup=popup_text,
                color='red',
                fill=True,
                fillColor='red',
                fillOpacity=0.6
            ).add_to(fire_cluster)

        # Add heat map
        heat_data = [[row.geometry.y, row.geometry.x] for idx, row in gdf.iterrows()]
        plugins.HeatMap(heat_data, radius=15).add_to(m)

        # Add layer control
        folium.LayerControl().add_to(m)

        if save_path:
            m.save(save_path)

        return m

    def plot_risk_heatmap(
        self,
        gdf: gpd.GeoDataFrame,
        risk_col: str = 'fire_risk',
        title: str = "Wildfire Risk Heatmap",
        save_path: Optional[str] = None
    ):
        """
        Plot risk heatmap

        Args:
            gdf: GeoDataFrame with risk predictions
            risk_col: Risk column name
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        gdf.plot(
            column=risk_col,
            ax=ax,
            legend=True,
            cmap='YlOrRd',
            edgecolor='black',
            linewidth=0.5
        )

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix

        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            save_path: Path to save figure
        """
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        class_names: List[str],
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curves for multiclass classification

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            class_names: Class names
            save_path: Path to save figure
        """
        from sklearn.preprocessing import label_binarize
        from sklearn.metrics import roc_auc_score

        # Binarize labels
        n_classes = len(class_names)
        y_true_bin = label_binarize(y_true, classes=range(n_classes))

        fig, ax = plt.subplots(figsize=self.figsize)

        # Plot ROC curve for each class
        for i, class_name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            auc = roc_auc_score(y_true_bin[:, i], y_pred_proba[:, i])

            ax.plot(fpr, tpr, label=f'{class_name} (AUC = {auc:.2f})', linewidth=2)

        ax.plot([0, 1], [0, 1], 'k--', label='Random')

        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance

        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to plot
            save_path: Path to save figure
        """
        importance_df = importance_df.head(top_n).sort_values('importance')

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.barh(importance_df['feature'], importance_df['importance'])

        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_training_history(
        self,
        history: dict,
        save_path: Optional[str] = None
    ):
        """
        Plot training history

        Args:
            history: Dictionary with training metrics
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Loss plot
        ax1.plot(history['train_losses'], label='Train Loss', linewidth=2)
        ax1.plot(history['val_losses'], label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy plot
        ax2.plot(history['train_accuracies'], label='Train Accuracy', linewidth=2)
        ax2.plot(history['val_accuracies'], label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_temporal_trends(
        self,
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        title: str = "Temporal Trends",
        save_path: Optional[str] = None
    ):
        """
        Plot temporal trends

        Args:
            df: DataFrame with time series data
            date_col: Date column name
            value_col: Value column name
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        df = df.sort_values(date_col)

        ax.plot(df[date_col], df[value_col], linewidth=2)
        ax.fill_between(df[date_col], df[value_col], alpha=0.3)

        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel(value_col, fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def create_interactive_dashboard(
        self,
        gdf: gpd.GeoDataFrame,
        risk_col: str = 'fire_risk',
        save_path: Optional[str] = None
    ):
        """
        Create interactive dashboard using Plotly

        Args:
            gdf: GeoDataFrame with predictions
            risk_col: Risk column name
            save_path: Path to save HTML
        """
        # Create scatter mapbox
        fig = px.scatter_mapbox(
            gdf,
            lat=gdf.geometry.y,
            lon=gdf.geometry.x,
            color=risk_col,
            size_max=15,
            zoom=6,
            mapbox_style="open-street-map",
            title="Wildfire Risk Prediction Dashboard"
        )

        fig.update_layout(
            height=600,
            margin={"r": 0, "t": 40, "l": 0, "b": 0}
        )

        if save_path:
            fig.write_html(save_path)

        fig.show()

    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        features: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot correlation heatmap

        Args:
            df: DataFrame with features
            features: List of features to include
            save_path: Path to save figure
        """
        if features:
            df = df[features]

        corr = df.corr()

        fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            corr,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            ax=ax
        )

        ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()


def demo_visualizations():
    """Demonstrate visualization capabilities"""

    # Create synthetic data
    np.random.seed(42)
    n_points = 100

    # Create GeoDataFrame
    from shapely.geometry import Point

    points = [Point(x, y) for x, y in zip(
        np.random.uniform(-120, -115, n_points),
        np.random.uniform(35, 40, n_points)
    )]

    gdf = gpd.GeoDataFrame({
        'geometry': points,
        'fire_risk': np.random.choice(['low', 'medium', 'high'], n_points),
        'date': pd.date_range('2024-01-01', periods=n_points)
    }, crs='EPSG:4326')

    # Initialize visualizer
    viz = WildfireVisualizer()

    # Plot fire locations
    print("Creating fire location plot...")
    viz.plot_fire_locations(gdf, title="Synthetic Fire Locations")

    # Create confusion matrix
    print("\nCreating confusion matrix...")
    y_true = np.random.randint(0, 3, 100)
    y_pred = np.random.randint(0, 3, 100)
    viz.plot_confusion_matrix(
        y_true, y_pred,
        labels=['Low', 'Medium', 'High']
    )


if __name__ == "__main__":
    demo_visualizations()
