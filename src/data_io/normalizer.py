"""
Data normalization utilities for PC-MG-MoE system.
Handles input/output scaling to improve training stability.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
import pickle
from pathlib import Path


class DataNormalizer:
    """
    Handles normalization and denormalization of input/output data.
    
    Key transformations:
    - Percentage features (PE, PP, PS, PVC, OTHER): scale from [0,100] to [0,1]
    - Temperature: standardize (z-score normalization) 
    - Catalyst: already binary [0,1]
    - Outputs: scale from [0,max_value] to [0,1] using actual data range
    """
    
    def __init__(self):
        self.input_stats = {}
        self.output_stats = {}
        self.fitted = False
        
    def fit(self, datasets: Dict) -> None:
        """
        Fit normalizer parameters from training data.
        
        Args:
            datasets: Dict of {name: (df, input_cols, output_cols)}
        """
        all_inputs = []
        all_outputs = []
        
        # Collect all data
        for name, (df, input_cols, output_cols) in datasets.items():
            inputs = df[input_cols].values
            outputs = df[output_cols].values
            all_inputs.append(inputs)
            # Flatten outputs instead of stacking (since different dimensions)
            all_outputs.append(outputs.flatten())
        
        all_inputs = np.vstack(all_inputs)
        all_outputs = np.concatenate(all_outputs)  # Use concatenate instead of vstack
        
        # Compute input statistics
        # Assume columns are: PE, PP, PS, PVC, OTHER, Temperature, Catalyst
        percentage_cols = [0, 1, 2, 3, 4]  # PE, PP, PS, PVC, OTHER
        temp_col = 5
        catalyst_col = 6
        
        self.input_stats = {
            'percentage_min': 0.0,
            'percentage_max': 100.0,
            'temp_mean': float(all_inputs[:, temp_col].mean()),
            'temp_std': float(all_inputs[:, temp_col].std()),
            'catalyst_min': 0.0,
            'catalyst_max': 1.0,
        }
        
        # Compute output statistics (handle NaN values)
        valid_outputs = all_outputs[~np.isnan(all_outputs)]
        self.output_stats = {
            'min': float(valid_outputs.min()) if len(valid_outputs) > 0 else 0.0,
            'max': float(valid_outputs.max()) if len(valid_outputs) > 0 else 100.0,
            'mean': float(valid_outputs.mean()) if len(valid_outputs) > 0 else 50.0,
            'std': float(valid_outputs.std()) if len(valid_outputs) > 0 else 25.0,
        }
        
        self.fitted = True
        
        print(f"Fitted normalizer:")
        print(f"  Input - Temp mean: {self.input_stats['temp_mean']:.1f}, std: {self.input_stats['temp_std']:.1f}")
        print(f"  Output - Range: [{self.output_stats['min']:.1f}, {self.output_stats['max']:.1f}]")
        
    def normalize_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize input features.
        
        Args:
            x: (B, 7) input tensor [PE, PP, PS, PVC, OTHER, Temp, Catalyst]
            
        Returns:
            x_norm: normalized input tensor
        """
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        x_norm = x.clone()
        
        # Percentage features: [0,100] -> [0,1]
        x_norm[:, :5] = x_norm[:, :5] / 100.0
        
        # Temperature: standardize
        temp_mean = self.input_stats['temp_mean']
        temp_std = self.input_stats['temp_std']
        x_norm[:, 5] = (x_norm[:, 5] - temp_mean) / temp_std
        
        # Catalyst: already [0,1], no change needed
        
        return x_norm
    
    def normalize_outputs(self, y: torch.Tensor) -> torch.Tensor:
        """
        Normalize output targets.
        
        Args:
            y: (B, D) output tensor in original scale [0, ~104]
            
        Returns:
            y_norm: normalized outputs [0, 1]
        """
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        
        # Use actual data range for proper normalization
        y_min = self.output_stats['min']
        y_max = self.output_stats['max']
        
        # Scale to [0, 1] using actual data range
        return (y - y_min) / (y_max - y_min)
    
    def denormalize_outputs(self, y_norm: torch.Tensor) -> torch.Tensor:
        """
        Convert normalized outputs back to original scale.
        
        Args:
            y_norm: (B, D) normalized outputs [0, 1]
            
        Returns:
            y: outputs in original scale [0, ~104]
        """
        y_min = self.output_stats['min']
        y_max = self.output_stats['max']
        
        # Convert back to original scale
        return y_norm * (y_max - y_min) + y_min
    
    def save(self, path: str) -> None:
        """Save normalizer parameters."""
        save_dict = {
            'input_stats': self.input_stats,
            'output_stats': self.output_stats,
            'fitted': self.fitted,
        }
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)
            
    def load(self, path: str) -> None:
        """Load normalizer parameters."""
        with open(path, 'rb') as f:
            save_dict = pickle.load(f)
        self.input_stats = save_dict['input_stats']
        self.output_stats = save_dict['output_stats']
        self.fitted = save_dict['fitted']


def get_normalizer(datasets: Optional[Dict] = None, 
                   cache_path: str = "models/normalizer.pkl") -> DataNormalizer:
    """
    Get a fitted normalizer, either from cache or by fitting to data.
    
    Args:
        datasets: Training datasets to fit on (if not loading from cache)
        cache_path: Path to save/load normalizer
        
    Returns:
        Fitted DataNormalizer
    """
    cache_path = Path(cache_path)
    
    # Try loading from cache first
    if cache_path.exists():
        normalizer = DataNormalizer()
        normalizer.load(str(cache_path))
        print(f"Loaded normalizer from {cache_path}")
        return normalizer
    
    # Fit new normalizer
    if datasets is None:
        from data_io.dataset import load_all_datasets
        datasets = load_all_datasets()
    
    normalizer = DataNormalizer()
    normalizer.fit(datasets)
    
    # Cache for future use
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    normalizer.save(str(cache_path))
    print(f"Saved normalizer to {cache_path}")
    
    return normalizer
