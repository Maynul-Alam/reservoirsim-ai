"""
ML Surrogate model for reservoir simulation.

This module trains and evaluates machine learning models
to approximate the reservoir simulator.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
import time as timer
import pickle
from dataclasses import dataclass, field


@dataclass
class SurrogateResult:
    """Results from surrogate model training and evaluation."""
    
    model_name: str
    model: Any
    scaler: Optional[Any] = None
    train_time: float = 0.0
    predict_time: float = 0.0
    metrics_train: Dict[str, float] = field(default_factory=dict)
    metrics_val: Dict[str, float] = field(default_factory=dict)
    metrics_test: Dict[str, float] = field(default_factory=dict)
    feature_importance: Optional[pd.DataFrame] = None
    
    def summary(self) -> str:
        """Print summary of surrogate model."""
        lines = [
            "=" * 60,
            f"SURROGATE MODEL: {self.model_name}",
            "=" * 60,
            f"Train Time: {self.train_time:.4f} seconds",
            f"Predict Time: {self.predict_time:.4f} seconds",
            "",
            "Test Metrics:",
        ]
        for key, value in self.metrics_test.items():
            lines.append(f"  {key}: {value:.6f}")
        
        if self.feature_importance is not None:
            lines.append("")
            lines.append("Feature Importance:")
            for _, row in self.feature_importance.iterrows():
                lines.append(f"  {row['feature']}: {row['importance']:.4f}")
        
        return "\n".join(lines)


class SurrogateBuilder:
    """
    Build and train ML surrogate models.
    
    Supports multiple model types:
    - Linear Regression (baseline)
    - Ridge Regression
    - Random Forest
    - Gradient Boosting
    """
    
    def __init__(
        self,
        model_type: str = 'random_forest',
        **kwargs
    ):
        """
        Initialize the surrogate builder.
        
        Parameters
        ----------
        model_type : str
            Type of model: 'linear', 'ridge', 'random_forest', 'gradient_boosting'
        **kwargs : Additional arguments passed to the model
        """
        self.model_type = model_type
        self.kwargs = kwargs
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_names = None
    
    def _create_model(self) -> Any:
        """Create the underlying ML model with appropriate parameters."""
        if self.model_type == 'linear':
            # LinearRegression does not accept random_state or other hyperparameters
            return LinearRegression()
        elif self.model_type == 'ridge':
            # Ridge does not accept random_state
            alpha = self.kwargs.get('alpha', 1.0)
            return Ridge(alpha=alpha)
        elif self.model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', 10),
                min_samples_split=self.kwargs.get('min_samples_split', 2),
                min_samples_leaf=self.kwargs.get('min_samples_leaf', 1),
                random_state=self.kwargs.get('random_state', 42),
                n_jobs=-1,
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=self.kwargs.get('n_estimators', 100),
                max_depth=self.kwargs.get('max_depth', 3),
                learning_rate=self.kwargs.get('learning_rate', 0.1),
                random_state=self.kwargs.get('random_state', 42),
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.DataFrame] = None,
        scale: bool = True,
    ) -> 'SurrogateBuilder':
        """
        Train the surrogate model.
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.DataFrame
            Training targets
        X_val : pd.DataFrame, optional
            Validation features
        y_val : pd.DataFrame, optional
            Validation targets
        scale : bool, default=True
            Whether to scale features
        
        Returns
        -------
        self : SurrogateBuilder
            Returns self for method chaining
        """
        self.feature_names = X_train.columns.tolist()
        self.target_names = y_train.columns.tolist()
        
        # Scale features
        if scale:
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            if X_val is not None:
                X_val_scaled = self.scaler.transform(X_val)
        else:
            X_train_scaled = X_train.values
            X_val_scaled = X_val.values if X_val is not None else None
        
        # Create and train model
        start_time = timer.time()
        self.model = self._create_model()
        
        # Check if model supports multi-output
        if hasattr(self.model, 'n_outputs_'):
            self.model.fit(X_train_scaled, y_train)
        else:
            # For models that don't support multi-output natively
            from sklearn.multioutput import MultiOutputRegressor
            self.model = MultiOutputRegressor(self.model, n_jobs=-1)
            self.model.fit(X_train_scaled, y_train)
        
        self.train_time = timer.time() - start_time
        
        # Evaluate
        self.metrics_train = self._evaluate(X_train_scaled, y_train, "train")
        
        if X_val is not None and y_val is not None:
            self.metrics_val = self._evaluate(X_val_scaled, y_val, "val")
        
        return self
    
    def _evaluate(
        self,
        X: np.ndarray,
        y_true: pd.DataFrame,
        set_name: str
    ) -> Dict[str, float]:
        """Evaluate the model on given data."""
        start_time = timer.time()
        y_pred = self.model.predict(X)
        self.predict_time = timer.time() - start_time
        
        metrics = {}
        for i, target in enumerate(self.target_names):
            y_true_i = y_true.iloc[:, i].values
            y_pred_i = y_pred[:, i] if y_pred.ndim > 1 else y_pred
            
            metrics[f'{target}_r2'] = r2_score(y_true_i, y_pred_i)
            metrics[f'{target}_rmse'] = np.sqrt(mean_squared_error(y_true_i, y_pred_i))
            metrics[f'{target}_mae'] = mean_absolute_error(y_true_i, y_pred_i)
        
        # Average metrics across targets
        avg_r2 = np.mean([metrics[f'{t}_r2'] for t in self.target_names])
        avg_rmse = np.mean([metrics[f'{t}_rmse'] for t in self.target_names])
        avg_mae = np.mean([metrics[f'{t}_mae'] for t in self.target_names])
        
        metrics[f'avg_r2'] = avg_r2
        metrics[f'avg_rmse'] = avg_rmse
        metrics[f'avg_mae'] = avg_mae
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions using the trained surrogate.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        
        Returns
        -------
        pd.DataFrame
            Predicted outputs
        """
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X.values
        
        start_time = timer.time()
        y_pred = self.model.predict(X_scaled)
        self.predict_time = timer.time() - start_time
        
        # Convert to DataFrame
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)
        
        return pd.DataFrame(y_pred, columns=self.target_names)
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Extract feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_)
        else:
            return None
        
        # For multi-output models
        if importances.ndim > 1:
            # Average across outputs
            importances = np.mean(importances, axis=0)
        
        if len(importances) != len(self.feature_names):
            return None
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        })
        df = df.sort_values('importance', ascending=False)
        
        return df
    
    def get_result(self) -> SurrogateResult:
        """Get the surrogate model results."""
        return SurrogateResult(
            model_name=self.model_type,
            model=self.model,
            scaler=self.scaler,
            train_time=self.train_time,
            predict_time=self.predict_time,
            metrics_train=self.metrics_train,
            metrics_val=self.metrics_val if hasattr(self, 'metrics_val') else {},
            metrics_test={},
            feature_importance=self.get_feature_importance(),
        )
    
    def save(self, filepath: str) -> None:
        """Save the trained surrogate model."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'target_names': self.target_names,
                'model_type': self.model_type,
                'kwargs': self.kwargs,
            }, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'SurrogateBuilder':
        """Load a trained surrogate model."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        builder = cls(data['model_type'], **data['kwargs'])
        builder.model = data['model']
        builder.scaler = data['scaler']
        builder.feature_names = data['feature_names']
        builder.target_names = data['target_names']
        
        return builder


def compare_surrogates(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.DataFrame] = None,
    model_types: List[str] = ['linear', 'ridge', 'random_forest', 'gradient_boosting'],
    scale: bool = True,
    verbose: bool = True,
) -> Dict[str, SurrogateResult]:
    """
    Compare multiple surrogate models.
    
    Parameters
    ----------
    X_train, y_train : pd.DataFrame
        Training data
    X_test, y_test : pd.DataFrame
        Test data
    X_val, y_val : pd.DataFrame, optional
        Validation data
    model_types : List[str]
        Types of models to compare
    scale : bool, default=True
        Whether to scale features
    verbose : bool, default=True
        Print progress
    
    Returns
    -------
    Dict[str, SurrogateResult]
        Results for each model type
    """
    results = {}
    
    for model_type in model_types:
        if verbose:
            print(f"\nTraining {model_type}...")
        
        builder = SurrogateBuilder(model_type=model_type, random_state=42)
        
        if X_val is not None and y_val is not None:
            builder.fit(X_train, y_train, X_val, y_val, scale=scale)
        else:
            builder.fit(X_train, y_train, scale=scale)
        
        # Evaluate on test set
        X_test_scaled = builder.scaler.transform(X_test) if builder.scaler else X_test.values
        y_pred = builder.model.predict(X_test_scaled)
        
        # Store test metrics
        result = builder.get_result()
        
        # Compute test metrics
        for i, target in enumerate(builder.target_names):
            y_true_i = y_test.iloc[:, i].values
            y_pred_i = y_pred[:, i] if y_pred.ndim > 1 else y_pred
            
            result.metrics_test[f'{target}_r2'] = r2_score(y_true_i, y_pred_i)
            result.metrics_test[f'{target}_rmse'] = np.sqrt(mean_squared_error(y_true_i, y_pred_i))
            result.metrics_test[f'{target}_mae'] = mean_absolute_error(y_true_i, y_pred_i)
        
        # Average test metrics
        avg_r2 = np.mean([result.metrics_test[f'{t}_r2'] for t in builder.target_names])
        avg_rmse = np.mean([result.metrics_test[f'{t}_rmse'] for t in builder.target_names])
        avg_mae = np.mean([result.metrics_test[f'{t}_mae'] for t in builder.target_names])
        
        result.metrics_test['avg_r2'] = avg_r2
        result.metrics_test['avg_rmse'] = avg_rmse
        result.metrics_test['avg_mae'] = avg_mae
        
        results[model_type] = result
        
        if verbose:
            print(f"   Test R²: {avg_r2:.4f}")
            print(f"   Test RMSE: {avg_rmse:.4e}")
    
    return results