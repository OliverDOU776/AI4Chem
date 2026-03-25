"""Data embedding visualization functions."""

from typing import List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

__all__ = ["plot_embedding"]


def plot_embedding(
    df: pd.DataFrame,
    features: List[str],
    method: str = "umap",
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Plot 2D embedding of the data using UMAP or PCA.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the features
    features : List[str]
        List of feature column names to use for embedding
    method : str, default="umap"
        Embedding method to use ("umap" or "pca")
    ax : plt.Axes, optional
        Matplotlib axes to plot on. If None, creates new figure
        
    Returns
    -------
    plt.Axes
        The matplotlib axes containing the plot
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))
        
    # Prepare data: only use numeric columns
    X = df[features].select_dtypes(include=[np.number]).dropna()
    if len(features) != len(X.columns):
        print(f"Warning: Dropped non-numeric columns: {set(features) - set(X.columns)}")
    
    # Perform embedding
    if method.lower() == "umap":
        try:
            import umap
            reducer = umap.UMAP(random_state=42)
            embedding = reducer.fit_transform(X)
        except ImportError:
            print("UMAP not installed, falling back to PCA")
            method = "pca"
            
    if method.lower() == "pca":
        reducer = PCA(n_components=2)
        embedding = reducer.fit_transform(X)
        
    # Plot
    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        alpha=0.5,
        c=np.arange(len(embedding)),
        cmap='viridis'
    )
    
    ax.set_title(f'{method.upper()} Embedding of {len(features)} Features')
    ax.set_xlabel(f'{method.upper()} Component 1')
    ax.set_ylabel(f'{method.upper()} Component 2')
    
    return ax 