"""
Adaptive constraint enforcement for PC-MG-MoE system.
Implements dynamic weight adjustment for constraints based on optimization progress and case difficulty.
"""

import torch
from typing import Dict, Tuple, List

def adaptive_constraint_weights(epoch: int, max_epochs: int, base_weights: Dict[str, float]) -> Dict[str, float]:
    """
    Adaptively adjust constraint weights based on training progress.
    Starts with lower weights and gradually increases them as training progresses.
    
    Args:
        epoch: current epoch number
        max_epochs: total number of epochs
        base_weights: initial weights for different constraints
        
    Returns:
        adjusted_weights: dictionary of adjusted constraint weights
    """
    progress = epoch / max_epochs
    adjusted_weights = {}
    
    # Gradually increase the constraint weights
    for key, base_weight in base_weights.items():
        # Sigmoid-like scaling that starts lower and increases over time
        import math
        scale_factor = 1.0 / (1.0 + math.exp(-10 * (progress - 0.5)))
        adjusted_weights[key] = base_weight * (0.2 + 0.8 * scale_factor)
    
    return adjusted_weights


def hierarchical_constraint_loss(y: torch.Tensor, 
                                col_idx: Dict[str, int], 
                                ps_mask=None, 
                                pvc_mask=None,
                                weights: Dict[str, float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute hierarchical constraints with adaptive weights.
    Breaks down each constraint into components and applies different weights.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        ps_mask: Optional (B,) boolean mask for polystyrene samples
        pvc_mask: Optional (B,) boolean mask for PVC samples
        weights: dictionary of weights for each penalty term
        
    Returns:
        total_loss: weighted sum of all penalty terms
        penalties: dictionary of individual penalty terms (unweighted)
    """
    if weights is None:
        weights = {
            'mass_balance': 1.0,
            'non_negativity': 10.0,  # Stronger weight on non-negative constraint
            'h2_balance': 1.0,
            'h3_upper': 1.0,
            'h3_lower': 1.0,
            'pvc_styrene': 5.0,  # Important conditional rule
            'ps_styrene': 2.0,
            'ps_aromatics': 2.0
        }
    
    # Initialize penalties dictionary
    penalties = {}
    device = y.device
    
    # Mass balance penalty: encourage sum ≤ 1 with smooth penalty
    total = y.sum(1)
    penalties['mass_balance'] = torch.mean(smooth_constraint_penalty(total - 1.0))
    
    # Non-negativity penalty (should be near zero with relu)
    neg_values = torch.relu(-y)
    penalties['non_negativity'] = torch.mean(neg_values.sum(1))
    
    # H2 constraint: Gasoline + Diesel + Wax ≈ Liquid (sub2 only)
    keys_h2 = [
        "Gasoline range hydrocarbons (C5-C12)",
        "Diesel range hydrocarbons (C13-C20)", 
        "Wax (>C21)",
        "Liquid"
    ]
    if all(k in col_idx for k in keys_h2):
        gs_idx = col_idx[keys_h2[0]]
        ds_idx = col_idx[keys_h2[1]]
        wx_idx = col_idx[keys_h2[2]]
        li_idx = col_idx[keys_h2[3]]
        
        sub_sum = y[:, gs_idx] + y[:, ds_idx] + y[:, wx_idx]
        liquid = y[:, li_idx]
        
        # Use smooth L1 loss for better gradients
        penalties['h2_balance'] = torch.mean(smooth_constraint_penalty(sub_sum - liquid))
    else:
        penalties['h2_balance'] = torch.tensor(0.0, device=device)
    
    # H3 constraint: BTX + Styrene ≤ Aromatics ≤ Liquid
    aro_idx = None
    if "Aromatics" in col_idx:
        aro_idx = col_idx["Aromatics"]
    elif "Aromatics " in col_idx:  # Handle space in name
        aro_idx = col_idx["Aromatics "]
    
    if aro_idx is not None and "Liquid" in col_idx:
        liq_idx = col_idx["Liquid"]
        
        aro = y[:, aro_idx]
        liq = y[:, liq_idx]
        
        # Aromatics should be ≤ Liquid - use smooth penalty
        penalties['h3_upper'] = torch.mean(smooth_constraint_penalty(aro - liq))
        
        # BTX + Styrene should be ≤ Aromatics - use smooth penalty
        if "BTX" in col_idx and "Styrene" in col_idx:
            btx_idx = col_idx["BTX"]
            sty_idx = col_idx["Styrene"]
            btx_sty_sum = y[:, btx_idx] + y[:, sty_idx]
            penalties['h3_lower'] = torch.mean(smooth_constraint_penalty(btx_sty_sum - aro))
        else:
            penalties['h3_lower'] = torch.tensor(0.0, device=device)
    else:
        penalties['h3_upper'] = torch.tensor(0.0, device=device)
        penalties['h3_lower'] = torch.tensor(0.0, device=device)
    
    # Conditional rule 1: If polymer == PVC → forbid styrene
    if pvc_mask is not None and "Styrene" in col_idx:
        sty_idx = col_idx["Styrene"]
        sty_values = y[:, sty_idx]
        
        # Only penalize styrene for PVC samples (where pvc_mask is True)
        pvc_mask_expanded = pvc_mask.unsqueeze(-1)
        
        # Progressive penalization based on value - higher styrene gets higher penalty
        pvc_styrene_penalty = torch.where(
            pvc_mask_expanded, 
            sty_values * (1.0 + sty_values * 5.0),  # Increase penalty quadratically
            torch.zeros_like(sty_values)
        )
        penalties['pvc_styrene'] = torch.mean(pvc_styrene_penalty)
    else:
        penalties['pvc_styrene'] = torch.tensor(0.0, device=device)
    
    # Conditional rule 2: If polymer == PS → encourage aromatics & styrene
    if ps_mask is not None and "Styrene" in col_idx:
        sty_idx = col_idx["Styrene"]
        sty_values = y[:, sty_idx]
        
        # Make 2D for broadcasting
        ps_mask_expanded = ps_mask.unsqueeze(-1)
            
        # Penalty for low styrene in PS samples with smooth transition at threshold
        threshold = 0.3
        ps_styrene_penalty = torch.where(
            ps_mask_expanded, 
            smooth_threshold_penalty(sty_values, threshold),
            torch.zeros_like(sty_values)
        )
        penalties['ps_styrene'] = torch.mean(ps_styrene_penalty)
        
        # Penalty for low aromatics in PS samples (if column exists)
        if aro_idx is not None:
            aro_values = y[:, aro_idx]
            ps_aromatics_penalty = torch.where(
                ps_mask_expanded, 
                smooth_threshold_penalty(aro_values, threshold),
                torch.zeros_like(aro_values)
            )
            penalties['ps_aromatics'] = torch.mean(ps_aromatics_penalty)
        else:
            penalties['ps_aromatics'] = torch.tensor(0.0, device=device)
    else:
        penalties['ps_styrene'] = torch.tensor(0.0, device=device)
        penalties['ps_aromatics'] = torch.tensor(0.0, device=device)
    
    # Compute total weighted loss
    total_loss = torch.tensor(0.0, device=device)
    for key, penalty in penalties.items():
        if key in weights:
            total_loss = total_loss + weights[key] * penalty
    
    return total_loss, penalties


def smooth_constraint_penalty(diff: torch.Tensor) -> torch.Tensor:
    """
    Smooth penalty function that reduces gradient explosion for large constraint violations.
    Uses a Huber-like loss: quadratic for small violations, linear for large ones.
    
    Args:
        diff: constraint violation measure (should be ≤ 0 for satisfaction)
        
    Returns:
        penalty: smoothed penalty values
    """
    # For constraint where diff ≤ 0 means satisfaction
    violation = torch.relu(diff)
    return torch.where(
        violation < 1.0,
        0.5 * violation ** 2,  # Quadratic for small violations
        violation - 0.5        # Linear for large violations
    )


def smooth_threshold_penalty(values: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Smooth penalty function for threshold constraints with continuous gradient.
    Creates a smooth transition around the threshold.
    
    Args:
        values: the values to compare against threshold
        threshold: the target minimum value
        
    Returns:
        penalty: smoothed penalty values (0 when value ≥ threshold)
    """
    # We want values to be at least 'threshold'
    diff = threshold - values
    
    # Use sigmoid to create smooth transition at threshold
    # Scale by 10 for sharper transition
    return torch.sigmoid(10 * diff) * diff
