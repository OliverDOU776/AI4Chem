"""Temperature distribution plotting functions."""

from typing import Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

__all__ = ["plot_temperature_distribution"]


def plot_temperature_distribution(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Plot temperature distribution with histogram and KDE.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing temperature data
    ax : plt.Axes, optional
        Matplotlib axes to plot on. If None, creates new figure
        
    Returns
    -------
    plt.Axes
        The matplotlib axes containing the plot
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
        
    # Plot histogram
    ax.hist(df['Reaction temperature (℃)'], bins=30, density=True, alpha=0.6, color='blue')
    
    # Plot KDE
    kde = stats.gaussian_kde(df['Reaction temperature (℃)'].dropna())
    x_range = np.linspace(df['Reaction temperature (℃)'].min(), df['Reaction temperature (℃)'].max(), 100)
    ax.plot(x_range, kde(x_range), 'r-', lw=2)
    
    ax.set_title('Temperature Distribution')
    ax.set_xlabel('Temperature')
    ax.set_ylabel('Density')
    
    return ax 