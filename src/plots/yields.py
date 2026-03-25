"""Yield plotting functions."""

from typing import List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["boxplot_yields"]


def boxplot_yields(
    df: pd.DataFrame,
    columns: List[str],
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Create boxplot of yields, excluding negative values.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing yield data
    columns : List[str]
        List of column names containing yield data
    ax : plt.Axes, optional
        Matplotlib axes to plot on. If None, creates new figure
        
    Returns
    -------
    plt.Axes
        The matplotlib axes containing the plot
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
        
    # Filter out negative values and remove empty columns
    data = []
    valid_columns = []

    yield_cols = [
        'Liquid',
        'Gas',
        'Solid',
        'Gasoline range hydrocarbons (C5-C12)',
        'Diesel range hydrocarbons (C13-C20)',
        'Wax (>C21)',
        'Aromatics',
        'BTX',
        'Styrene',
    ] 

    for col in yield_cols:
        filtered_data = df[col][df[col] >= 0]
        if len(filtered_data) > 0:  # Only include columns with valid data
            data.append(filtered_data)
            valid_columns.append(col)
    
    if not data:  # If no valid data remains
        raise ValueError("No valid yield data found after filtering negative values")
    
    # Create boxplot with only valid columns
    ax.boxplot(data, labels=valid_columns, showfliers=False)
    ax.set_xticklabels(valid_columns, rotation=30, ha='right')
    ax.set_title('Yield Distribution by Column')
    ax.set_ylabel('Yield')
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    return ax 
