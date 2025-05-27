"""
Dataset loading utilities for PC-MG-MoE system.
"""

from pathlib import Path
import pandas as pd
from typing import List, Tuple, Dict, Any
import torch
from torch.utils.data import Dataset


def load_dataset(xlsx_path: Path) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Read one sub*.xlsx and split columns into inputs & outputs.
    Rule:
    • inputs = first 7 columns (PE…Catalyst)
    • outputs = remaining columns (2–4 depending on file)
    Returns (df, input_cols, output_cols).
    Values are cast to float32.
    """
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    df = df.astype("float32")
    input_cols = list(df.columns[:7])
    output_cols = list(df.columns[7:])
    return df, input_cols, output_cols


def load_all_datasets() -> Dict[str, Tuple[pd.DataFrame, List[str], List[str]]]:
    """Load all sub-datasets and return as dictionary."""
    datasets = {}
    for i in range(1, 5):
        path = Path(f"data/raw/sub{i}.xlsx")
        df, input_cols, output_cols = load_dataset(path)
        datasets[f"sub{i}"] = (df, input_cols, output_cols)
    return datasets


def get_global_column_mapping() -> Dict[str, int]:
    """
    Create a global column mapping for all possible output columns.
    This maps column names to indices in the full 10-dimensional output space.
    """
    # All possible output columns from all sub-datasets
    all_output_cols = [
        "Liquid", "Gas", "Solid",  # sub1
        "Gasoline range hydrocarbons (C5-C12)", "Diesel range hydrocarbons (C13-C20)", "Wax (>C21)",  # sub2 (+ Liquid)
        "Aromatics",  # sub3 (+ Liquid)
        "BTX", "Styrene"  # sub4 (+ Liquid)
    ]
    
    # Remove duplicates while preserving order
    unique_cols = []
    seen = set()
    for col in all_output_cols:
        if col not in seen:
            unique_cols.append(col)
            seen.add(col)
    
    return {col: idx for idx, col in enumerate(unique_cols)}


def get_expert_column_indices() -> List[List[int]]:
    """
    Get the column indices that each expert predicts.
    Returns a list of index lists for experts 1-4.
    """
    global_mapping = get_global_column_mapping()
    
    # Define which columns each expert predicts
    expert_cols = [
        ["Liquid", "Gas", "Solid"],  # expert 1 (sub1)
        ["Liquid", "Gasoline range hydrocarbons (C5-C12)", "Diesel range hydrocarbons (C13-C20)", "Wax (>C21)"],  # expert 2 (sub2)
        ["Liquid", "Aromatics"],  # expert 3 (sub3)
        ["Liquid", "BTX", "Styrene"]  # expert 4 (sub4)
    ]
    
    return [[global_mapping[col] for col in cols] for cols in expert_cols]


class ChemDataset(Dataset):
    """PyTorch dataset for chemical reaction data."""
    
    def __init__(self, df: pd.DataFrame, input_cols: List[str], output_cols: List[str]):
        self.df = df
        self.input_cols = input_cols
        self.output_cols = output_cols
        
        # Convert to tensors
        self.X = torch.tensor(df[input_cols].values, dtype=torch.float32)
        self.y = torch.tensor(df[output_cols].values, dtype=torch.float32)
        
        # Create missing mask for inputs
        self.missing_mask = torch.isnan(self.X).float()
        
        # Create PS mask (polystyrene samples)
        ps_idx = input_cols.index("PS")
        self.ps_mask = self.X[:, ps_idx] > 0
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.X[idx],
            "y": self.y[idx],
            "missing_mask": self.missing_mask[idx],
            "ps_mask": self.ps_mask[idx]
        }


def create_missing_mask(x: torch.Tensor) -> torch.Tensor:
    """Create missing value mask (1 for missing, 0 for present)."""
    return torch.isnan(x).float()


def create_ps_mask(x: torch.Tensor, ps_col_idx: int = 2) -> torch.Tensor:
    """Create polystyrene mask (True for PS samples)."""
    return x[:, ps_col_idx] > 0 