#!/usr/bin/env python3
"""
Missing Value Handling Strategies for Baseline Models

This module implements various traditional missing value imputation strategies
commonly used in machine learning, which we compare against our MoE approach.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

SEED = 42


class MissingValueStrategy:
    """Base class for missing value handling strategies."""
    
    def __init__(self, name: str):
        self.name = name
        self.fitted = False
    
    def fit(self, X: pd.DataFrame) -> 'MissingValueStrategy':
        """Fit the imputation strategy."""
        raise NotImplementedError
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted strategy."""
        raise NotImplementedError
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform data."""
        return self.fit(X).transform(X)


class ZeroFillStrategy(MissingValueStrategy):
    """Fill missing values with zeros."""
    
    def __init__(self):
        super().__init__("Zero Fill")
    
    def fit(self, X: pd.DataFrame) -> 'ZeroFillStrategy':
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(0.0)


class MeanFillStrategy(MissingValueStrategy):
    """Fill missing values with column means."""
    
    def __init__(self):
        super().__init__("Mean Fill")
        self.imputer = SimpleImputer(strategy='mean', fill_value=0)
    
    def fit(self, X: pd.DataFrame) -> 'MeanFillStrategy':
        self.imputer.fit(X)
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_imputed = self.imputer.transform(X)
        return pd.DataFrame(X_imputed, columns=X.columns, index=X.index)


class MedianFillStrategy(MissingValueStrategy):
    """Fill missing values with column medians."""
    
    def __init__(self):
        super().__init__("Median Fill")
        self.imputer = SimpleImputer(strategy='median', fill_value=0)
    
    def fit(self, X: pd.DataFrame) -> 'MedianFillStrategy':
        self.imputer.fit(X)
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_imputed = self.imputer.transform(X)
        return pd.DataFrame(X_imputed, columns=X.columns, index=X.index)


class KNNFillStrategy(MissingValueStrategy):
    """Fill missing values using K-Nearest Neighbors."""
    
    def __init__(self, n_neighbors: int = 5):
        super().__init__(f"KNN Fill (k={n_neighbors})")
        self.imputer = KNNImputer(n_neighbors=n_neighbors)
    
    def fit(self, X: pd.DataFrame) -> 'KNNFillStrategy':
        self.imputer.fit(X)
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_imputed = self.imputer.transform(X)
        return pd.DataFrame(X_imputed, columns=X.columns, index=X.index)


class IterativeFillStrategy(MissingValueStrategy):
    """Fill missing values using iterative imputation (MICE-like)."""
    
    def __init__(self, max_iter: int = 10):
        super().__init__(f"Iterative Fill (iter={max_iter})")
        self.imputer = IterativeImputer(
            max_iter=max_iter, 
            random_state=SEED,
            initial_strategy='mean'
        )
    
    def fit(self, X: pd.DataFrame) -> 'IterativeFillStrategy':
        self.imputer.fit(X)
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_imputed = self.imputer.transform(X)
        return pd.DataFrame(X_imputed, columns=X.columns, index=X.index)


class ForwardFillStrategy(MissingValueStrategy):
    """Forward fill missing values (carry forward last observation)."""
    
    def __init__(self):
        super().__init__("Forward Fill")
    
    def fit(self, X: pd.DataFrame) -> 'ForwardFillStrategy':
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Forward fill, then backward fill for any remaining NaNs
        return X.fillna(method='ffill').fillna(method='bfill').fillna(0)


class ChemistryAwareFillStrategy(MissingValueStrategy):
    """Chemistry-aware filling using domain knowledge."""
    
    def __init__(self):
        super().__init__("Chemistry-Aware Fill")
        self.column_defaults = {}
    
    def fit(self, X: pd.DataFrame) -> 'ChemistryAwareFillStrategy':
        """Learn chemistry-aware defaults from data."""
        self.column_defaults = {}
        
        for col in X.columns:
            if 'PE' in col or 'PP' in col or 'PS' in col or 'PVC' in col or 'OTHER' in col:
                # Polymer fractions: use mean of non-zero values
                non_zero_vals = X[col][X[col] > 0]
                if len(non_zero_vals) > 0:
                    self.column_defaults[col] = non_zero_vals.mean()
                else:
                    self.column_defaults[col] = 0.0
            elif 'temperature' in col.lower() or 'temp' in col.lower():
                # Temperature: use median
                self.column_defaults[col] = X[col].median()
            elif 'catalyst' in col.lower():
                # Catalyst: use mode (most common value)
                self.column_defaults[col] = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
            elif any(product in col for product in ['Gas', 'Liquid', 'Solid', 'Gasoline', 'Diesel', 'Wax', 'Aromatics', 'BTX', 'Styrene']):
                # Product yields: use mean of positive values
                positive_vals = X[col][X[col] > 0]
                if len(positive_vals) > 0:
                    self.column_defaults[col] = positive_vals.mean()
                else:
                    self.column_defaults[col] = 0.0
            else:
                # Default: use median
                self.column_defaults[col] = X[col].median()
        
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_filled = X.copy()
        for col, default_val in self.column_defaults.items():
            if col in X_filled.columns:
                X_filled[col] = X_filled[col].fillna(default_val)
        return X_filled


def get_all_strategies() -> Dict[str, MissingValueStrategy]:
    """Get all available missing value strategies."""
    return {
        'zero_fill': ZeroFillStrategy(),
        'mean_fill': MeanFillStrategy(),
        'median_fill': MedianFillStrategy(),
        'knn_fill': KNNFillStrategy(n_neighbors=5),
        'iterative_fill': IterativeFillStrategy(max_iter=10),
        'forward_fill': ForwardFillStrategy(),
        'chemistry_aware': ChemistryAwareFillStrategy()
    }


def analyze_missing_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze missing value patterns in the dataset."""
    missing_info = {
        'total_samples': len(df),
        'missing_by_column': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
        'samples_with_missing': df.isnull().any(axis=1).sum(),
        'complete_samples': (~df.isnull().any(axis=1)).sum(),
        'missing_patterns': {}
    }
    
    # Analyze common missing patterns
    missing_patterns = df.isnull().groupby(df.isnull().apply(tuple, axis=1)).size()
    missing_info['missing_patterns'] = {
        str(pattern): count for pattern, count in missing_patterns.items()
    }
    
    return missing_info 