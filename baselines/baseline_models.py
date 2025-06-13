#!/usr/bin/env python3
"""
Baseline Models for Polymer Pyrolysis Prediction

This module implements traditional machine learning baselines to compare
against our PC-MG-MoE approach, using various missing value strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import pickle
import json
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from .missing_value_strategies import get_all_strategies, analyze_missing_patterns

SEED = 42


class BaselineModel:
    """Base class for baseline models."""
    
    def __init__(self, name: str, model, missing_strategy: str = 'mean_fill'):
        self.name = name
        self.model = model
        self.missing_strategy = missing_strategy
        self.scaler = StandardScaler()
        self.fitted = False
        self.imputer = None
    
    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> 'BaselineModel':
        """Fit the baseline model."""
        # Get missing value strategy
        strategies = get_all_strategies()
        self.imputer = strategies[self.missing_strategy]
        
        # Handle missing values
        X_imputed = self.imputer.fit_transform(X)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_imputed)
        
        # Fit model
        self.model.fit(X_scaled, y)
        self.fitted = True
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Handle missing values
        X_imputed = self.imputer.transform(X)
        
        # Scale features
        X_scaled = self.scaler.transform(X_imputed)
        
        # Predict
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_).mean(axis=0) if len(self.model.coef_.shape) > 1 else np.abs(self.model.coef_)
        else:
            return None


def create_baseline_models() -> Dict[str, BaselineModel]:
    """Create all baseline models with different configurations."""
    models = {}
    
    # Random Forest variants
    models['rf_mean'] = BaselineModel(
        "Random Forest (Mean Fill)",
        RandomForestRegressor(
            n_estimators=50, 
            max_depth=8, 
            random_state=SEED,
            n_jobs=-1
        ),
        missing_strategy='mean_fill'
    )
    
    models['rf_knn'] = BaselineModel(
        "Random Forest (KNN Fill)",
        RandomForestRegressor(
            n_estimators=50, 
            max_depth=8, 
            random_state=SEED,
            n_jobs=-1
        ),
        missing_strategy='knn_fill'
    )
    
    models['rf_chemistry'] = BaselineModel(
        "Random Forest (Chemistry-Aware)",
        RandomForestRegressor(
            n_estimators=50, 
            max_depth=8, 
            random_state=SEED,
            n_jobs=-1
        ),
        missing_strategy='chemistry_aware'
    )
    
    # Gradient Boosting variants
    models['gbm_mean'] = BaselineModel(
        "Gradient Boosting (Mean Fill)",
        GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            random_state=SEED
        ),
        missing_strategy='mean_fill'
    )
    
    models['gbm_knn'] = BaselineModel(
        "Gradient Boosting (KNN Fill)",
        GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            random_state=SEED
        ),
        missing_strategy='knn_fill'
    )
    
    # Neural Network variants
    models['mlp_mean'] = BaselineModel(
        "MLP Neural Network (Mean Fill)",
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=300,
            random_state=SEED,
            early_stopping=True,
            validation_fraction=0.2
        ),
        missing_strategy='mean_fill'
    )
    
    models['mlp_iterative'] = BaselineModel(
        "MLP Neural Network (Iterative Fill)",
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=300,
            random_state=SEED,
            early_stopping=True,
            validation_fraction=0.2
        ),
        missing_strategy='iterative_fill'
    )
    
    # Linear models - these work directly with multi-output
    models['ridge_mean'] = BaselineModel(
        "Ridge Regression (Mean Fill)",
        Ridge(alpha=1.0, random_state=SEED),
        missing_strategy='mean_fill'
    )
    
    models['lasso_knn'] = BaselineModel(
        "Lasso Regression (KNN Fill)",
        MultiOutputRegressor(Lasso(alpha=0.1, random_state=SEED)),
        missing_strategy='knn_fill'
    )
    
    # Support Vector Regression
    models['svr_chemistry'] = BaselineModel(
        "SVR (Chemistry-Aware)",
        SVR(kernel='rbf', C=1.0, gamma='scale'),
        missing_strategy='chemistry_aware'
    )
    
    return models


def evaluate_model(model: BaselineModel, X: pd.DataFrame, y: pd.DataFrame, 
                   cv_folds: int = 5) -> Dict[str, Any]:
    """Evaluate a baseline model using cross-validation."""
    
    # Prepare data
    strategies = get_all_strategies()
    imputer = strategies[model.missing_strategy]
    X_imputed = imputer.fit_transform(X)
    
    # Handle missing values in target
    # Remove samples where all target values are missing
    valid_target_mask = ~y.isnull().all(axis=1)
    X_clean = X_imputed[valid_target_mask]
    y_clean = y[valid_target_mask]
    
    # For remaining missing targets, use simple forward fill then backward fill
    y_filled = y_clean.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    print(f"    Using {len(X_clean)} samples after cleaning targets")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Determine if we need MultiOutputRegressor
    needs_multi_output = (y_filled.shape[1] > 1 and 
                         not hasattr(model.model, 'fit') or 
                         type(model.model).__name__ in ['SVR', 'GradientBoostingRegressor', 'MLPRegressor'])
    
    # Cross-validation
    kf = KFold(n_splits=min(cv_folds, len(X_clean)//2), shuffle=True, random_state=SEED)
    
    mse_scores = []
    r2_scores = []
    mae_scores = []
    
    for train_idx, val_idx in kf.split(X_scaled):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y_filled.iloc[train_idx], y_filled.iloc[val_idx]
        
        # Create and fit model
        if needs_multi_output:
            temp_model = MultiOutputRegressor(type(model.model)(**model.model.get_params()))
        else:
            temp_model = type(model.model)(**model.model.get_params())
        
        try:
            temp_model.fit(X_train, y_train)
            
            # Predict
            y_pred = temp_model.predict(X_val)
            
            # Ensure prediction shape matches target shape
            if y_pred.ndim == 1 and y_val.shape[1] > 1:
                # Single output model predicting multiple targets - replicate prediction
                y_pred = np.column_stack([y_pred] * y_val.shape[1])
            
            # Calculate metrics
            mse_scores.append(mean_squared_error(y_val, y_pred))
            r2_scores.append(r2_score(y_val, y_pred))
            mae_scores.append(mean_absolute_error(y_val, y_pred))
            
        except Exception as e:
            print(f"      Fold failed: {e}")
            continue
    
    if not mse_scores:
        raise ValueError("All cross-validation folds failed")
    
    return {
        'mse_mean': np.mean(mse_scores),
        'mse_std': np.std(mse_scores),
        'r2_mean': np.mean(r2_scores),
        'r2_std': np.std(r2_scores),
        'mae_mean': np.mean(mae_scores),
        'mae_std': np.std(mae_scores),
        'missing_strategy': model.missing_strategy,
        'n_folds_successful': len(mse_scores)
    }


def run_baseline_comparison(data_path: str = "data/raw/all.xlsx") -> Dict[str, Any]:
    """Run comprehensive baseline comparison."""
    
    print("🔬 Loading and analyzing dataset...")
    
    # Load data
    df = pd.read_excel(data_path)
    
    # Define input/output columns
    input_cols = ['PE', 'PP', 'PS', 'PVC', 'OTHER', 'Reaction temperature (℃)', 'Catalyst']
    output_cols = ['Gas', 'Liquid', 'Solid']
    
    # Check if all columns exist
    missing_input_cols = [col for col in input_cols if col not in df.columns]
    missing_output_cols = [col for col in output_cols if col not in df.columns]
    
    if missing_input_cols:
        print(f"⚠️  Missing input columns: {missing_input_cols}")
    if missing_output_cols:
        print(f"⚠️  Missing output columns: {missing_output_cols}")
        # Try alternative names
        alternative_outputs = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['gas', 'liquid', 'solid']):
                alternative_outputs.append(col)
        if alternative_outputs:
            output_cols = alternative_outputs[:3]  # Take first 3 matches
            print(f"✓ Using alternative output columns: {output_cols}")
    
    # Preprocess data
    X = df[input_cols].copy()
    y = df[output_cols].copy()
    
    # Handle categorical Catalyst column
    if 'Catalyst' in X.columns:
        # Convert categorical values to numeric
        catalyst_mapping = {'No': 0, 'Yes': 1, 'no': 0, 'yes': 1, 0: 0, 1: 1}
        X['Catalyst'] = X['Catalyst'].map(catalyst_mapping).fillna(0)
        print(f"✓ Converted Catalyst column: {X['Catalyst'].value_counts().to_dict()}")
    
    # Ensure all columns are numeric
    for col in X.columns:
        if X[col].dtype == 'object':
            try:
                X[col] = pd.to_numeric(X[col], errors='coerce')
            except:
                print(f"⚠️  Could not convert {col} to numeric")
    
    for col in y.columns:
        if y[col].dtype == 'object':
            try:
                y[col] = pd.to_numeric(y[col], errors='coerce')
            except:
                print(f"⚠️  Could not convert {col} to numeric")
    
    # Remove any rows with all NaN outputs
    valid_rows = ~y.isnull().all(axis=1)
    X = X[valid_rows]
    y = y[valid_rows]
    
    print(f"✓ Using {len(X)} samples after preprocessing")
    
    # Analyze missing patterns
    print("📊 Analyzing missing value patterns...")
    missing_analysis = analyze_missing_patterns(df)
    
    print(f"  Total samples: {missing_analysis['total_samples']}")
    print(f"  Complete samples: {missing_analysis['complete_samples']}")
    print(f"  Samples with missing: {missing_analysis['samples_with_missing']}")
    print("  Missing by column:")
    for col, count in missing_analysis['missing_by_column'].items():
        if count > 0:
            pct = missing_analysis['missing_percentage'][col]
            print(f"    {col}: {count} ({pct:.1f}%)")
    
    # Create and evaluate baseline models
    print("\n🤖 Training and evaluating baseline models...")
    models = create_baseline_models()
    results = {}
    
    for model_name, model in models.items():
        print(f"  Evaluating {model.name}...")
        try:
            result = evaluate_model(model, X, y, cv_folds=5)
            result['model_name'] = model.name
            results[model_name] = result
            
            print(f"    MSE: {result['mse_mean']:.4f} ± {result['mse_std']:.4f}")
            print(f"    R²:  {result['r2_mean']:.4f} ± {result['r2_std']:.4f}")
            print(f"    MAE: {result['mae_mean']:.4f} ± {result['mae_std']:.4f}")
            
        except Exception as e:
            print(f"    ❌ Failed: {e}")
            results[model_name] = {'error': str(e)}
    
    # Compile final results
    comparison_results = {
        'data_info': {
            'dataset_path': data_path,
            'n_samples': len(df),
            'n_samples_used': len(X),
            'input_columns': input_cols,
            'output_columns': output_cols
        },
        'missing_analysis': missing_analysis,
        'model_results': results,
        'best_models': {}
    }
    
    # Find best models by metric
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    
    if valid_results:
        best_mse = min(valid_results.items(), key=lambda x: x[1]['mse_mean'])
        best_r2 = max(valid_results.items(), key=lambda x: x[1]['r2_mean'])
        best_mae = min(valid_results.items(), key=lambda x: x[1]['mae_mean'])
        
        comparison_results['best_models'] = {
            'lowest_mse': {'model': best_mse[0], 'value': best_mse[1]['mse_mean']},
            'highest_r2': {'model': best_r2[0], 'value': best_r2[1]['r2_mean']},
            'lowest_mae': {'model': best_mae[0], 'value': best_mae[1]['mae_mean']}
        }
    
    return comparison_results


def save_baseline_results(results: Dict[str, Any], output_dir: str = "baselines/results"):
    """Save baseline comparison results."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save JSON results
    with open(output_path / "baseline_comparison.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save CSV summary
    model_results = []
    for model_name, result in results['model_results'].items():
        if 'error' not in result:
            model_results.append({
                'model': model_name,
                'model_name': result['model_name'],
                'missing_strategy': result['missing_strategy'],
                'mse_mean': result['mse_mean'],
                'mse_std': result['mse_std'],
                'r2_mean': result['r2_mean'],
                'r2_std': result['r2_std'],
                'mae_mean': result['mae_mean'],
                'mae_std': result['mae_std']
            })
    
    if model_results:
        df_results = pd.DataFrame(model_results)
        df_results.to_csv(output_path / "baseline_summary.csv", index=False)
    
    print(f"✅ Results saved to {output_path}")
    
    return output_path 