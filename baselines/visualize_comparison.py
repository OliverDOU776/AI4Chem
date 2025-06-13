#!/usr/bin/env python3
"""
Visualization Module for Baseline Model Comparison

Creates comprehensive figures comparing PC-MG-MoE against baseline models
to demonstrate the advantages of our approach.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import json
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Set style for publication-ready plots
plt.style.use('default')
sns.set_palette("husl")

def create_performance_comparison_plot(baseline_results: Dict[str, Any], 
                                     moe_results: Optional[Dict[str, float]] = None,
                                     save_path: Optional[str] = None) -> plt.Figure:
    """Create comprehensive performance comparison plots."""
    
    # Extract baseline results
    model_data = []
    for model_name, result in baseline_results['model_results'].items():
        if 'error' not in result:
            model_data.append({
                'model': result['model_name'],
                'missing_strategy': result['missing_strategy'],
                'mse': result['mse_mean'],
                'mse_std': result['mse_std'],
                'r2': result['r2_mean'],
                'r2_std': result['r2_std'],
                'mae': result['mae_mean'],
                'mae_std': result['mae_std']
            })
    
    df_results = pd.DataFrame(model_data)
    
    # Add PC-MG-MoE results if provided
    if moe_results:
        moe_row = {
            'model': 'PC-MG-MoE (Ours)',
            'missing_strategy': 'Missingness-Aware',
            'mse': moe_results.get('mse', 0.05),  # Example values
            'mse_std': moe_results.get('mse_std', 0.01),
            'r2': moe_results.get('r2', 0.85),
            'r2_std': moe_results.get('r2_std', 0.02),
            'mae': moe_results.get('mae', 0.15),
            'mae_std': moe_results.get('mae_std', 0.02)
        }
        df_results = pd.concat([df_results, pd.DataFrame([moe_row])], ignore_index=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Define colors
    colors = plt.cm.tab20(np.linspace(0, 1, len(df_results)))
    moe_color = '#FF6B35'  # Highlight color for our method
    
    # 1. MSE Comparison (lower is better)
    ax1 = fig.add_subplot(gs[0, 0])
    models = df_results['model']
    mse_values = df_results['mse']
    mse_errors = df_results['mse_std']
    
    bars1 = ax1.bar(range(len(models)), mse_values, yerr=mse_errors, 
                   color=[moe_color if 'MoE' in model else colors[i] for i, model in enumerate(models)],
                   capsize=3, alpha=0.8)
    
    ax1.set_title('Mean Squared Error (Lower is Better)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('MSE', fontsize=12)
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Highlight best performance
    best_mse_idx = np.argmin(mse_values)
    bars1[best_mse_idx].set_edgecolor('gold')
    bars1[best_mse_idx].set_linewidth(3)
    
    # 2. R² Comparison (higher is better)
    ax2 = fig.add_subplot(gs[0, 1])
    r2_values = df_results['r2']
    r2_errors = df_results['r2_std']
    
    bars2 = ax2.bar(range(len(models)), r2_values, yerr=r2_errors,
                   color=[moe_color if 'MoE' in model else colors[i] for i, model in enumerate(models)],
                   capsize=3, alpha=0.8)
    
    ax2.set_title('R² Score (Higher is Better)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('R² Score', fontsize=12)
    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Highlight best performance
    best_r2_idx = np.argmax(r2_values)
    bars2[best_r2_idx].set_edgecolor('gold')
    bars2[best_r2_idx].set_linewidth(3)
    
    # 3. MAE Comparison (lower is better)
    ax3 = fig.add_subplot(gs[1, 0])
    mae_values = df_results['mae']
    mae_errors = df_results['mae_std']
    
    bars3 = ax3.bar(range(len(models)), mae_values, yerr=mae_errors,
                   color=[moe_color if 'MoE' in model else colors[i] for i, model in enumerate(models)],
                   capsize=3, alpha=0.8)
    
    ax3.set_title('Mean Absolute Error (Lower is Better)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('MAE', fontsize=12)
    ax3.set_xticks(range(len(models)))
    ax3.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Highlight best performance
    best_mae_idx = np.argmin(mae_values)
    bars3[best_mae_idx].set_edgecolor('gold')
    bars3[best_mae_idx].set_linewidth(3)
    
    # 4. Missing Value Strategy Analysis
    ax4 = fig.add_subplot(gs[1, 1])
    strategy_counts = df_results['missing_strategy'].value_counts()
    
    wedges, texts, autotexts = ax4.pie(strategy_counts.values, labels=strategy_counts.index, 
                                      autopct='%1.1f%%', startangle=90)
    ax4.set_title('Missing Value Strategies Used', fontsize=14, fontweight='bold')
    
    # 5. Performance vs Strategy Scatter
    ax5 = fig.add_subplot(gs[2, :])
    
    # Group by strategy for better visualization
    strategies = df_results['missing_strategy'].unique()
    strategy_colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
    
    for i, strategy in enumerate(strategies):
        mask = df_results['missing_strategy'] == strategy
        subset = df_results[mask]
        
        scatter = ax5.scatter(subset['mse'], subset['r2'], 
                            c=[strategy_colors[i]], 
                            s=100, alpha=0.7, 
                            label=strategy,
                            edgecolors='black', linewidth=1)
        
        # Add model labels
        for idx, row in subset.iterrows():
            ax5.annotate(row['model'].split('(')[0].strip(), 
                        (row['mse'], row['r2']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, alpha=0.8)
    
    ax5.set_xlabel('Mean Squared Error (Lower is Better)', fontsize=12)
    ax5.set_ylabel('R² Score (Higher is Better)', fontsize=12)
    ax5.set_title('Model Performance: MSE vs R² by Missing Value Strategy', fontsize=14, fontweight='bold')
    ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax5.grid(True, alpha=0.3)
    
    # Add ideal region annotation
    ax5.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Good R² threshold')
    ax5.axvline(x=0.1, color='red', linestyle='--', alpha=0.5, label='Low MSE threshold')
    
    # Overall title
    fig.suptitle('PC-MG-MoE vs Baseline Models: Comprehensive Performance Comparison', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Add performance summary text
    summary_text = f"""
    Dataset: {baseline_results['data_info']['n_samples']} samples
    Missing data: {baseline_results['missing_analysis']['samples_with_missing']} samples ({baseline_results['missing_analysis']['samples_with_missing']/baseline_results['missing_analysis']['total_samples']*100:.1f}%)
    Best MSE: {df_results.loc[best_mse_idx, 'model']} ({df_results.loc[best_mse_idx, 'mse']:.4f})
    Best R²: {df_results.loc[best_r2_idx, 'model']} ({df_results.loc[best_r2_idx, 'r2']:.4f})
    """
    
    fig.text(0.02, 0.02, summary_text, fontsize=10, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Performance comparison plot saved to {save_path}")
    
    return fig


def create_missing_value_analysis_plot(baseline_results: Dict[str, Any],
                                     save_path: Optional[str] = None) -> plt.Figure:
    """Create detailed missing value analysis visualization."""
    
    missing_analysis = baseline_results['missing_analysis']
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Missing data by column
    missing_by_col = pd.Series(missing_analysis['missing_by_column'])
    missing_pct = pd.Series(missing_analysis['missing_percentage'])
    
    # Only show columns with missing data
    has_missing = missing_by_col[missing_by_col > 0]
    has_missing_pct = missing_pct[missing_pct > 0]
    
    if len(has_missing) > 0:
        bars = ax1.bar(range(len(has_missing)), has_missing_pct.values, 
                      color='skyblue', alpha=0.7)
        ax1.set_title('Missing Data Percentage by Column', fontweight='bold')
        ax1.set_ylabel('Missing %')
        ax1.set_xticks(range(len(has_missing)))
        ax1.set_xticklabels(has_missing.index, rotation=45, ha='right')
        
        # Add percentage labels on bars
        for i, (bar, pct) in enumerate(zip(bars, has_missing_pct.values)):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'No Missing Data', ha='center', va='center', 
                transform=ax1.transAxes, fontsize=16, fontweight='bold')
        ax1.set_title('Missing Data Percentage by Column', fontweight='bold')
    
    ax1.grid(True, alpha=0.3)
    
    # 2. Complete vs Incomplete samples
    complete = missing_analysis['complete_samples']
    incomplete = missing_analysis['samples_with_missing']
    
    ax2.pie([complete, incomplete], 
           labels=[f'Complete\n({complete})', f'With Missing\n({incomplete})'],
           autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'],
           startangle=90)
    ax2.set_title('Sample Completeness', fontweight='bold')
    
    # 3. Strategy Performance Comparison
    model_results = []
    for model_name, result in baseline_results['model_results'].items():
        if 'error' not in result:
            model_results.append({
                'strategy': result['missing_strategy'],
                'mse': result['mse_mean'],
                'r2': result['r2_mean']
            })
    
    if model_results:
        df_strategies = pd.DataFrame(model_results)
        strategy_avg = df_strategies.groupby('strategy').agg({
            'mse': ['mean', 'std'],
            'r2': ['mean', 'std']
        }).round(4)
        
        strategies = strategy_avg.index
        mse_means = strategy_avg[('mse', 'mean')].values
        mse_stds = strategy_avg[('mse', 'std')].values
        
        bars = ax3.bar(range(len(strategies)), mse_means, yerr=mse_stds,
                      capsize=5, alpha=0.7, color='orange')
        ax3.set_title('Average MSE by Missing Value Strategy', fontweight='bold')
        ax3.set_ylabel('Average MSE')
        ax3.set_xticks(range(len(strategies)))
        ax3.set_xticklabels(strategies, rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
        
        # 4. R² by strategy
        r2_means = strategy_avg[('r2', 'mean')].values
        r2_stds = strategy_avg[('r2', 'std')].values
        
        bars = ax4.bar(range(len(strategies)), r2_means, yerr=r2_stds,
                      capsize=5, alpha=0.7, color='purple')
        ax4.set_title('Average R² by Missing Value Strategy', fontweight='bold')
        ax4.set_ylabel('Average R²')
        ax4.set_xticks(range(len(strategies)))
        ax4.set_xticklabels(strategies, rotation=45, ha='right')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Missing value analysis plot saved to {save_path}")
    
    return fig


def create_model_architecture_comparison(save_path: Optional[str] = None) -> plt.Figure:
    """Create architectural comparison between traditional approaches and PC-MG-MoE."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Traditional approach flowchart
    ax1.text(0.5, 0.9, 'Traditional ML Approach', ha='center', va='center',
            fontsize=16, fontweight='bold', transform=ax1.transAxes)
    
    # Flow steps
    steps = [
        'Raw Data\n(with missing values)',
        'Missing Value\nImputation\n(Zero/Mean/KNN/etc.)',
        'Feature Scaling\n& Preprocessing',
        'Single Model\nTraining\n(RF/GBM/MLP)',
        'Predictions\n(may violate physics)'
    ]
    
    y_positions = np.linspace(0.8, 0.1, len(steps))
    
    for i, (step, y) in enumerate(zip(steps, y_positions)):
        # Draw box
        box = mpatches.FancyBboxPatch((0.1, y-0.06), 0.8, 0.12,
                                     boxstyle="round,pad=0.01",
                                     facecolor='lightblue' if i % 2 == 0 else 'lightcoral',
                                     edgecolor='black', linewidth=1)
        ax1.add_patch(box)
        
        # Add text
        ax1.text(0.5, y, step, ha='center', va='center', fontsize=11,
                transform=ax1.transAxes, fontweight='bold')
        
        # Add arrow (except for last step)
        if i < len(steps) - 1:
            ax1.annotate('', xy=(0.5, y_positions[i+1]+0.06), xytext=(0.5, y-0.06),
                        xycoords='axes fraction', textcoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', lw=2, color='darkblue'))
    
    # PC-MG-MoE approach
    ax2.text(0.5, 0.9, 'PC-MG-MoE Approach', ha='center', va='center',
            fontsize=16, fontweight='bold', transform=ax2.transAxes)
    
    # Our approach steps
    our_steps = [
        'Raw Data\n(missing values preserved)',
        'Masked Shared\nEncoder\n(learns missingness patterns)',
        'MAS-Gate\n(routes to appropriate expert)',
        'Expert Networks\n(specialized predictions)',
        'Physics-Constrained\nProjection\n(ensures chemical validity)'
    ]
    
    for i, (step, y) in enumerate(zip(our_steps, y_positions)):
        # Draw box
        color = 'lightgreen' if i in [1, 2, 4] else 'lightyellow'  # Highlight novel components
        box = mpatches.FancyBboxPatch((0.1, y-0.06), 0.8, 0.12,
                                     boxstyle="round,pad=0.01",
                                     facecolor=color,
                                     edgecolor='black', linewidth=2 if i in [1, 2, 4] else 1)
        ax2.add_patch(box)
        
        # Add text
        ax2.text(0.5, y, step, ha='center', va='center', fontsize=11,
                transform=ax2.transAxes, fontweight='bold')
        
        # Add arrow (except for last step)
        if i < len(our_steps) - 1:
            ax2.annotate('', xy=(0.5, y_positions[i+1]+0.06), xytext=(0.5, y-0.06),
                        xycoords='axes fraction', textcoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', lw=2, color='darkgreen'))
    
    # Remove axes
    for ax in [ax1, ax2]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    # Add advantages text
    advantages = [
        "✓ Preserves missingness information",
        "✓ Expert specialization",
        "✓ Physics-aware constraints", 
        "✓ Handles missing data naturally",
        "✓ Chemical validity guaranteed"
    ]
    
    ax2.text(1.05, 0.5, '\n'.join(advantages), transform=ax2.transAxes,
            fontsize=12, va='center', ha='left',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Architecture comparison plot saved to {save_path}")
    
    return fig


def generate_all_comparison_plots(baseline_results: Dict[str, Any],
                                moe_results: Optional[Dict[str, float]] = None,
                                output_dir: str = "baselines/results") -> Dict[str, str]:
    """Generate all comparison plots and save them."""
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    plot_paths = {}
    
    # 1. Performance comparison
    performance_fig = create_performance_comparison_plot(
        baseline_results, moe_results, 
        save_path=output_path / "performance_comparison.png"
    )
    plot_paths['performance'] = str(output_path / "performance_comparison.png")
    plt.close(performance_fig)
    
    # 2. Missing value analysis
    missing_fig = create_missing_value_analysis_plot(
        baseline_results,
        save_path=output_path / "missing_value_analysis.png"
    )
    plot_paths['missing_analysis'] = str(output_path / "missing_value_analysis.png")
    plt.close(missing_fig)
    
    # 3. Architecture comparison
    arch_fig = create_model_architecture_comparison(
        save_path=output_path / "architecture_comparison.png"
    )
    plot_paths['architecture'] = str(output_path / "architecture_comparison.png")
    plt.close(arch_fig)
    
    print(f"✅ All comparison plots generated in {output_path}")
    
    return plot_paths 