"""
Data preprocessing utilities for PC-MG-MoE.
Handles normalization and scaling of input/output features.
"""

import torch
import pandas as pd
import numpy as np
from typing import Dict, Tuple
from pathlib import Path
import pickle


class DataNormalizer:
    """Handles normalization and denormalization of data."""
    
    def __init__(self):
        self.input_stats = {}
        self.output_stats = {}
        self.fitted = False
    
    def fit(self, datasets: Dict) -> None:
        """
        Fit normalizer to all datasets.
        
        Args:
            datasets: Dictionary of (df, input_cols, output_cols)
        """
        # Collect all input values
        all_inputs = {}
        all_outputs = {}
        
        for name, (df, input_cols, output_cols) in datasets.items():
            # Collect input values
            for col in input_cols:
                if col not in all_inputs:
                    all_inputs[col] = []
                if col in df.columns:
                    values = df[col].dropna().values
                    all_inputs[col].extend(values)
            
            # Collect output values  
            for col in output_cols:
                if col not in all_outputs:
                    all_outputs[col] = []
                if col in df.columns:
                    values = df[col].dropna().values
                    all_outputs[col].extend(values)
        
        # Compute input statistics
        for col, values in all_inputs.items():
            values = np.array(values)
            
            if col in ['PE', 'PP', 'PS', 'PVC', 'OTHER']:
                # Polymer percentages: normalize to 0-1
                self.input_stats[col] = {
                    'type': 'percentage',
                    'min': 0.0,
                    'max': 100.0,
                    'mean': values.mean(),
                    'std': values.std()
                }
            elif 'temperature' in col.lower():
                # Temperature: standardize
                self.input_stats[col] = {
                    'type': 'standardize',
                    'mean': values.mean(),
                    'std': values.std(),
                    'min': values.min(),
                    'max': values.max()
                }
            elif col == 'Catalyst':
                # Catalyst: already 0-1
                self.input_stats[col] = {
                    'type': 'none',
                    'mean': values.mean(),
                    'std': values.std()
                }
        
        # Compute output statistics
        for col, values in all_outputs.items():
            values = np.array(values)
            self.output_stats[col] = {
                'min': values.min(),
                'max': values.max(),
                'mean': values.mean(),
                'std': values.std()
            }
        
        self.fitted = True
        print(f"DataNormalizer fitted on {len(all_inputs)} input features and {len(all_outputs)} output features")
    
    def normalize_inputs(self, df: pd.DataFrame, input_cols: list) -> pd.DataFrame:
        """Normalize input features."""
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        df_norm = df.copy()
        
        for col in input_cols:
            if col in self.input_stats and col in df.columns:
                stats = self.input_stats[col]
                
                if stats['type'] == 'percentage':
                    # Scale 0-100 to 0-1
                    df_norm[col] = df[col] / 100.0
                elif stats['type'] == 'standardize':
                    # Z-score normalization
                    df_norm[col] = (df[col] - stats['mean']) / stats['std']
                # 'none' type: no change needed
        
        return df_norm
    
    def normalize_outputs(self, df: pd.DataFrame, output_cols: list) -> pd.DataFrame:
        """Normalize output features to 0-1 range."""
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        df_norm = df.copy()
        
        for col in output_cols:
            if col in self.output_stats and col in df.columns:
                stats = self.output_stats[col]
                # Min-max normalization to 0-1
                range_val = stats['max'] - stats['min']
                if range_val > 0:
                    df_norm[col] = (df[col] - stats['min']) / range_val
                else:
                    df_norm[col] = 0.0
        
        return df_norm
    
    def denormalize_outputs(self, predictions: torch.Tensor, output_cols: list) -> torch.Tensor:
        """Denormalize predictions back to original scale."""
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        pred_denorm = predictions.clone()
        
        for i, col in enumerate(output_cols):
            if col in self.output_stats:
                stats = self.output_stats[col]
                # Reverse min-max normalization
                range_val = stats['max'] - stats['min']
                pred_denorm[:, i] = pred_denorm[:, i] * range_val + stats['min']
        
        return pred_denorm
    
    def save(self, path: Path) -> None:
        """Save normalizer statistics."""
        with open(path, 'wb') as f:
            pickle.dump({
                'input_stats': self.input_stats,
                'output_stats': self.output_stats,
                'fitted': self.fitted
            }, f)
    
    @classmethod
    def load(cls, path: Path) -> 'DataNormalizer':
        """Load normalizer statistics."""
        normalizer = cls()
        with open(path, 'rb') as f:
            data = pickle.load(f)
            normalizer.input_stats = data['input_stats']
            normalizer.output_stats = data['output_stats']
            normalizer.fitted = data['fitted']
        return normalizer
    
    def print_stats(self) -> None:
        """Print normalization statistics."""
        print("\n=== DATA NORMALIZATION STATISTICS ===")
        print("\nInput Features:")
        for col, stats in self.input_stats.items():
            print(f"  {col}: {stats}")
        
        print("\nOutput Features:")
        for col, stats in self.output_stats.items():
            print(f"  {col}: min={stats['min']:.2f}, max={stats['max']:.2f}, mean={stats['mean']:.2f}")
