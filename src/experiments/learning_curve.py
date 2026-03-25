"""Learning curve analysis functions."""

from typing import List, Optional, Union
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

__all__ = ["run_learning_curve", "plot_learning_curve"]


def run_learning_curve(
    df: pd.DataFrame,
    target_cols: list[str],
    model: str = "RandomForest",
    k: int = 5
) -> pd.DataFrame:
    # ---------- 1. split features / targets -----------------
    feature_cols = [c for c in df.columns if c not in target_cols]
    
    # Debug print initial state
    print(f"Initial feature columns: {feature_cols}")
    print(f"Initial target columns: {target_cols}")
    print(f"Initial data shape: {df.shape}")

    # make targets numeric *before* dropna so coercion converts rogue strings → NaN
    df[target_cols] = (
        df[target_cols]
        .apply(pd.to_numeric, errors="coerce")    
        .astype(float)
    )

    valid_data = df[feature_cols + target_cols].dropna()
    if valid_data.empty:
        raise ValueError("No valid samples after cleaning; check missing values")
    
    print(f"Number of valid samples: {len(valid_data)}")
    print(f"Valid data shape: {valid_data.shape}")

    # ---------- 2. preprocessing ----------------------------
    numeric_features = valid_data[feature_cols].select_dtypes(
        include=["number"]
    ).columns.tolist()  # Convert to list for better handling
    categorical_features = [c for c in feature_cols if c not in numeric_features]
    
    # Debug print feature types
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    
    # Ensure we have features to work with
    if not numeric_features and not categorical_features:
        raise ValueError("No valid features found after preprocessing")

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("cat", OneHotEncoder(
            drop=None,
            sparse_output=False,
            handle_unknown="ignore"
        ), categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder='drop'  # Explicitly drop any columns not specified
    )

    # ---------- 3. model ------------------------------------
    if model == "RandomForest":
        regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unsupported model: {model}")

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    # Verify the pipeline works on a small subset
    try:
        print("Testing pipeline on first few samples...")
        X_test = valid_data[feature_cols].head()
        y_test = valid_data[target_cols].head()
        
        # Debug print test data
        print(f"X_test shape: {X_test.shape}")
        print(f"y_test shape: {y_test.shape}")
        print(f"y_test columns: {y_test.columns}")
        
        # If we have multiple target columns, use only the first one for now
        if len(target_cols) > 1:
            print("Warning: Multiple target columns detected. Using only the first one.")
            y_test = y_test[target_cols[0]]
        
        model_pipeline.fit(X_test, y_test)
        print("Pipeline test successful")
    except Exception as e:
        print(f"Pipeline test failed: {str(e)}")
        raise

    # ---------- 4. learning curve ---------------------------
    # Use only first target column if multiple targets
    y_data = valid_data[target_cols[0]] if len(target_cols) > 1 else valid_data[target_cols]
    
    print(f"Final X shape: {valid_data[feature_cols].shape}")
    print(f"Final y shape: {y_data.shape}")
    
    train_sizes, train_scores, test_scores = learning_curve(
        model_pipeline,
        valid_data[feature_cols],
        y_data,    # Use prepared target data
        cv=k,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5),  # Reduce number of points for faster execution
        error_score="raise"                   # easier debugging next time
    )

    # convert MAE back to positive numbers
    results = pd.DataFrame({
        "train_size":    train_sizes,
        "train_MAE":  -train_scores.mean(axis=1),
        "train_std":   train_scores.std(axis=1),
        "test_MAE":   -test_scores.mean(axis=1),
        "test_std":    test_scores.std(axis=1),
    })
    return results


def plot_learning_curve(
    result_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Plot learning curve results.
    
    Parameters
    ----------
    result_df : pd.DataFrame
        DataFrame containing learning curve results from run_learning_curve
    ax : plt.Axes, optional
        Matplotlib axes to plot on. If None, creates new figure
        
    Returns
    -------
    plt.Axes
        The matplotlib axes containing the plot
    """

    result_df.rename(columns={
        "train_MAE":  "train_mean_MAE",
        "train_std":  "train_std_MAE",
        "test_MAE":   "test_mean_MAE",
        "test_std":   "test_std_MAE"
    }, inplace=True)
    
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
        
    # Plot training scores
    ax.plot(
        result_df['train_size'],
        result_df['train_mean_MAE'],
        'o-',
        label='Training Score',
        color='blue',
        alpha=0.6
    )
    ax.fill_between(
        result_df['train_size'],
        result_df['train_mean_MAE'] - result_df['train_std_MAE'],
        result_df['train_mean_MAE'] + result_df['train_std_MAE'],
        alpha=0.1,
        color='blue'
    )
    
    # Plot test scores
    ax.plot(
        result_df['train_size'],
        result_df['test_mean_MAE'],
        'o-',
        label='Cross-validation Score',
        color='red',
        alpha=0.6
    )
    ax.fill_between(
        result_df['train_size'],
        result_df['test_mean_MAE'] - result_df['test_std_MAE'],
        result_df['test_mean_MAE'] + result_df['test_std_MAE'],
        alpha=0.1,
        color='red'
    )
    
    ax.set_title('Learning Curve')
    ax.set_xlabel('Training Examples')
    ax.set_ylabel('Mean Absolute Error')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    
    return ax 