"""Statistical analysis functions for the Chem-MoE project."""

from typing import List, Optional
import pandas as pd
import numpy as np

__all__ = ["report_missing", "describe_numericals"]


def report_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a report of missing values in the DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to analyze
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing missing value statistics per column:
        - rows: total number of rows
        - cols: total number of columns
        - null_count: count of null values
        - null_pct: percentage of null values
    """
    rows, cols = df.shape
    null_counts = df.isna().sum()
    null_pcts = (null_counts / rows) * 100
    
    return pd.DataFrame({
        'rows': rows,
        'cols': cols,
        'null_count': null_counts,
        'null_pct': null_pcts
    })


def describe_numericals(
    df: pd.DataFrame,
    percentiles: Optional[List[float]] = None
) -> pd.DataFrame:
    """Generate descriptive statistics for numerical columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to analyze
    percentiles : List[float], optional
        List of percentiles to include in the output.
        Default is [0.05, 0.5, 0.95]
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing descriptive statistics for numerical columns
    """
    if percentiles is None:
        percentiles = [0.05, 0.5, 0.95]
        
    return df.describe(percentiles=percentiles) 