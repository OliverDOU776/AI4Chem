"""
Data normalization utilities for PC-MG-MoE training.
Handles scale mismatch between input and output variables.
"""

import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle
from pathlib import Path
from typing import Dict, Tuple, Any
import logging

logger = logging.getLogger(__name__)

class ChemDataNormalizer:
    """
    Normalizer for chemical process data with proper handling of:
    1. Input features (polymers, temperature, catalyst)
    2. Output targets (yields in percentages)
    3. Missing value preservation
    """
    
    def __init__(self):
        self.input_scaler = StandardScaler()  # For input features
        self.output_scaler = MinMaxScaler(feature_range=(0, 1))  # For outputs (0-100% -> 0-1)
        self.input_fitted = False
        self.output_fitted = False
        self.input_columns = None
        self.output_columns = None
        
    def fit_inputs(self, X: pd.DataFrame, columns: list = None):
        """Fit input normalization."""
        if columns is not None:
            X = X[columns]
            self.input_columns = columns
        else:
            self.input_columns = X.columns.tolist()
            
        # Handle missing values by masking them during fitting
        X_clean = X.fillna(X.mean())  # Temporary fill for fitting
        self.input_scaler.fit(X_clean)
        self.input_fitted = True
        logger.info(f"Fitted input scaler on {len(self.input_columns)} features")
        
    def fit_outputs(self, y: pd.DataFrame, columns: list = None):
        """Fit output normalization."""
        if columns is not None:
            y = y[columns]
            self.output_columns = columns
        else:
            self.output_columns = y.columns.tolist()
            
        # Handle missing values by using only available data for fitting
        y_clean = y.dropna()
        if len(y_clean) == 0:
            logger.warning("No clean output data for fitting - using raw data")
            y_clean = y.fillna(0)
            
        self.output_scaler.fit(y_clean)
        self.output_fitted = True
        logger.info(f"Fitted output scaler on {len(self.output_columns)} targets")
        logger.info(f"Output scale: min={self.output_scaler.data_min_}, max={self.output_scaler.data_max_}")
        
    def transform_inputs(self, X: pd.DataFrame) -> np.ndarray:
        """Transform input features."""
        if not self.input_fitted:
            raise ValueError("Input scaler not fitted. Call fit_inputs() first.")
            
        if self.input_columns is not None:
            X = X[self.input_columns]
            
        # Preserve missing value locations
        missing_mask = X.isna()
        X_filled = X.fillna(X.mean())  # Fill missing for transformation
        X_transformed = self.input_scaler.transform(X_filled)
        
        # Restore missing values as NaN
        X_transformed[missing_mask.values] = np.nan
        
        return X_transformed
    
    def transform_outputs(self, y: pd.DataFrame) -> np.ndarray:
        """Transform output targets."""
        if not self.output_fitted:
            raise ValueError("Output scaler not fitted. Call fit_outputs() first.")
            
        if self.output_columns is not None:
            y = y[self.output_columns]
            
        # Preserve missing value locations
        missing_mask = y.isna()
        y_filled = y.fillna(0)  # Fill missing for transformation
        y_transformed = self.output_scaler.transform(y_filled)
        
        # Restore missing values as NaN
        y_transformed[missing_mask.values] = np.nan
        
        return y_transformed
    
    def inverse_transform_outputs(self, y_norm: np.ndarray) -> np.ndarray:
        """Inverse transform normalized outputs back to original scale."""
        if not self.output_fitted:
            raise ValueError("Output scaler not fitted.")
            
        return self.output_scaler.inverse_transform(y_norm)
    
    def fit_transform_inputs(self, X: pd.DataFrame) -> np.ndarray:
        """Fit and transform inputs in one step."""
        self.fit_inputs(X)
        return self.transform_inputs(X)
    
    def fit_transform_outputs(self, y: pd.DataFrame) -> np.ndarray:
        """Fit and transform outputs in one step."""
        self.fit_outputs(y)
        return self.transform_outputs(y)
    
    def save(self, path: Path):
        """Save normalizer to file."""
        data = {
            'input_scaler': self.input_scaler,
            'output_scaler': self.output_scaler,
            'input_fitted': self.input_fitted,
            'output_fitted': self.output_fitted,
            'input_columns': self.input_columns,
            'output_columns': self.output_columns
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Saved normalizer to {path}")
    
    @classmethod
    def load(cls, path: Path):
        """Load normalizer from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        normalizer = cls()
        normalizer.input_scaler = data['input_scaler']
        normalizer.output_scaler = data['output_scaler']
        normalizer.input_fitted = data['input_fitted']
        normalizer.output_fitted = data['output_fitted']
        normalizer.input_columns = data['input_columns']
        normalizer.output_columns = data['output_columns']
        
        logger.info(f"Loaded normalizer from {path}")
        return normalizer

def create_normalized_datasets() -> ChemDataNormalizer:
    """
    Create and save a normalizer for all datasets.
    Returns the fitted normalizer.
    """
    # Load all datasets
    from data_io.dataset import load_all_datasets
    
    datasets = load_all_datasets()
    
    # Combine all data for fitting
    all_inputs = []
    all_outputs = []
    
    for name, (df, input_cols, output_cols) in datasets.items():
        all_inputs.append(df[input_cols])
        all_outputs.append(df[output_cols])
        
    # Concatenate all data
    combined_inputs = pd.concat(all_inputs, ignore_index=True)
    combined_outputs = pd.concat(all_outputs, ignore_index=True)
    
    # Create and fit normalizer
    normalizer = ChemDataNormalizer()
    normalizer.fit_inputs(combined_inputs)
    normalizer.fit_outputs(combined_outputs)
    
    # Save normalizer
    normalizer.save(Path("models/data_normalizer.pkl"))
    
    logger.info("Created and saved data normalizer")
    logger.info(f"Input features: {normalizer.input_columns}")
    logger.info(f"Output targets: {normalizer.output_columns}")
    
    return normalizer

if __name__ == "__main__":
    # Create normalizer for the datasets
    logging.basicConfig(level=logging.INFO)
    normalizer = create_normalized_datasets()
    
    print("Data normalizer created successfully!")
    print(f"Input scaling: {normalizer.input_scaler.__class__.__name__}")
    print(f"Output scaling: {normalizer.output_scaler.__class__.__name__}")
    print(f"Output range: {normalizer.output_scaler.feature_range}")
