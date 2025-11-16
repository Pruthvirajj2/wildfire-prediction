"""
Setup script for Wildfire Risk Prediction package
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="wildfire_prediction",
    version="1.0.0",
    author="Wildfire Research Team",
    author_email="your.email@example.com",
    description="Wildfire Risk Prediction and Spread Modeling using ML and DL",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/wildfire_prediction",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: GIS",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "geopandas>=0.14.0",
        "rasterio>=1.3.0",
        "torch>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "folium>=0.15.0",
        "requests>=2.31.0",
        "pyyaml>=6.0",
        "jupyterlab>=4.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "gpu": [
            "torch>=2.0.0+cu118",
        ],
    },
    entry_points={
        "console_scripts": [
            "wildfire-predict=main:main",
        ],
    },
)
