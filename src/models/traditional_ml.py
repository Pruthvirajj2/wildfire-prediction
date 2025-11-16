"""
Traditional Machine Learning Models for Wildfire Risk Prediction
Random Forest, XGBoost, and ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve
)
from typing import Tuple, Dict, Optional, List
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class WildfireRiskClassifier:
    """Wildfire risk classification using traditional ML"""

    def __init__(
        self,
        model_type: str = 'random_forest',
        random_state: int = 42
    ):
        """
        Initialize classifier

        Args:
            model_type: Type of model ('random_forest', 'xgboost', 'gradient_boosting')
            random_state: Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_importance = None
        self.feature_names = None

        self._initialize_model()

    def _initialize_model(self):
        """Initialize the ML model"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                subsample=0.8,
                random_state=self.random_state
            )
        elif self.model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.model = xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=10,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=self.random_state,
                    use_label_encoder=False,
                    eval_metric='logloss'
                )
            except ImportError:
                print("XGBoost not installed. Using Random Forest instead.")
                self.model_type = 'random_forest'
                self._initialize_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def prepare_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'fire_risk',
        feature_cols: Optional[List[str]] = None,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training

        Args:
            df: DataFrame with features and target
            target_col: Target column name
            feature_cols: List of feature columns (if None, use all except target)
            test_size: Test set size

        Returns:
            X_train, X_test, y_train, y_test
        """
        df = df.copy()

        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))

        # Select features
        if feature_cols is None:
            feature_cols = [col for col in df.columns if col != target_col]

        self.feature_names = feature_cols

        X = df[feature_cols].values
        y = df[target_col].values

        # Encode labels if categorical
        if y.dtype == 'object' or isinstance(y[0], str):
            y = self.label_encoder.fit_transform(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )

        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validate: bool = True
    ) -> Dict[str, float]:
        """
        Train the model

        Args:
            X_train: Training features
            y_train: Training labels
            validate: Whether to perform cross-validation

        Returns:
            Training metrics
        """
        print(f"Training {self.model_type} model...")

        # Train model
        self.model.fit(X_train, y_train)

        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = self.model.feature_importances_

        # Cross-validation
        metrics = {}
        if validate:
            cv_scores = cross_val_score(
                self.model, X_train, y_train,
                cv=5, scoring='accuracy', n_jobs=-1
            )
            metrics['cv_accuracy_mean'] = cv_scores.mean()
            metrics['cv_accuracy_std'] = cv_scores.std()

            print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Training accuracy
        train_pred = self.model.predict(X_train)
        metrics['train_accuracy'] = accuracy_score(y_train, train_pred)

        return metrics

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, any]:
        """
        Evaluate the model

        Args:
            X_test: Test features
            y_test: Test labels
            verbose: Whether to print results

        Returns:
            Evaluation metrics
        """
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # ROC AUC (for binary and multiclass)
        try:
            if len(np.unique(y_test)) == 2:
                roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
            else:
                roc_auc = roc_auc_score(
                    y_test, y_pred_proba,
                    multi_class='ovr', average='weighted'
                )
        except:
            roc_auc = None

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm
        }

        if verbose:
            print("\nModel Evaluation Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            if roc_auc:
                print(f"ROC AUC: {roc_auc:.4f}")

            print("\nClassification Report:")
            target_names = self.label_encoder.classes_ if hasattr(self.label_encoder, 'classes_') else None
            print(classification_report(y_test, y_pred, target_names=target_names))

            print("\nConfusion Matrix:")
            print(cm)

        return metrics

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance is None:
            print("Feature importance not available for this model")
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importance
        })

        importance_df = importance_df.sort_values('importance', ascending=False)

        return importance_df.head(top_n)

    def predict_risk(
        self,
        X: np.ndarray,
        return_proba: bool = True
    ) -> np.ndarray:
        """
        Predict wildfire risk

        Args:
            X: Features
            return_proba: Whether to return probabilities

        Returns:
            Predictions or probabilities
        """
        X_scaled = self.scaler.transform(X)

        if return_proba:
            return self.model.predict_proba(X_scaled)
        else:
            predictions = self.model.predict(X_scaled)

            # Decode labels if needed
            if hasattr(self.label_encoder, 'classes_'):
                predictions = self.label_encoder.inverse_transform(predictions)

            return predictions

    def save_model(self, path: str):
        """
        Save model to disk

        Args:
            path: Path to save model
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'model_type': self.model_type
        }

        joblib.dump(model_data, path)
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        """
        Load model from disk

        Args:
            path: Path to load model from
        """
        model_data = joblib.load(path)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        self.model_type = model_data['model_type']

        print(f"Model loaded from {path}")

    def hyperparameter_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        param_grid: Optional[Dict] = None
    ) -> Dict:
        """
        Perform hyperparameter tuning

        Args:
            X_train: Training features
            y_train: Training labels
            param_grid: Parameter grid for search

        Returns:
            Best parameters
        """
        if param_grid is None:
            if self.model_type == 'random_forest':
                param_grid = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, 30],
                    'min_samples_split': [5, 10, 20]
                }
            elif self.model_type == 'xgboost':
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [5, 10, 15],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            else:
                param_grid = {}

        print("Performing hyperparameter tuning...")

        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=5,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best score: {grid_search.best_score_:.4f}")

        # Update model with best parameters
        self.model = grid_search.best_estimator_

        return grid_search.best_params_


def create_demo_dataset() -> pd.DataFrame:
    """Create synthetic dataset for demonstration"""

    np.random.seed(42)
    n_samples = 1000

    # Create features
    data = {
        'temperature': np.random.normal(25, 10, n_samples),
        'humidity': np.random.uniform(20, 80, n_samples),
        'wind_speed': np.random.exponential(15, n_samples),
        'precipitation': np.random.exponential(5, n_samples),
        'ndvi': np.random.uniform(-0.2, 0.8, n_samples),
        'slope': np.random.uniform(0, 45, n_samples),
        'elevation': np.random.uniform(0, 2000, n_samples),
        'days_since_rain': np.random.poisson(10, n_samples),
        'vpd': np.random.uniform(0, 5, n_samples),
    }

    df = pd.DataFrame(data)

    # Create target based on features (simplified risk logic)
    risk_score = (
        0.3 * (df['temperature'] > 30).astype(int) +
        0.2 * (df['humidity'] < 30).astype(int) +
        0.2 * (df['wind_speed'] > 20).astype(int) +
        0.1 * (df['ndvi'] < 0.3).astype(int) +
        0.1 * (df['days_since_rain'] > 14).astype(int) +
        0.1 * (df['slope'] > 30).astype(int)
    )

    # Convert to classes
    df['fire_risk'] = pd.cut(
        risk_score,
        bins=[-np.inf, 0.3, 0.6, 0.9, np.inf],
        labels=['no_fire', 'low_risk', 'medium_risk', 'high_risk']
    )

    return df


def main():
    """Example usage"""

    # Create demo dataset
    print("Creating demo dataset...")
    df = create_demo_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"\nTarget distribution:")
    print(df['fire_risk'].value_counts())

    # Initialize classifier
    classifier = WildfireRiskClassifier(model_type='random_forest')

    # Prepare data
    X_train, X_test, y_train, y_test = classifier.prepare_data(
        df, target_col='fire_risk'
    )

    # Train model
    train_metrics = classifier.train(X_train, y_train)

    # Evaluate model
    test_metrics = classifier.evaluate(X_test, y_test)

    # Feature importance
    print("\nTop 10 Most Important Features:")
    importance = classifier.get_feature_importance(top_n=10)
    print(importance)


if __name__ == "__main__":
    main()
