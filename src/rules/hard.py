"""
Hard chemical constraints for PC-MG-MoE system.
Implements H1-H3 as differentiable projection functions.
"""

import torch
from typing import Dict


def project_chem(y: torch.Tensor, col_idx: Dict[str, int]) -> torch.Tensor:
    """
    Enforce H1–H3 in a single differentiable pass.
    
    Args:
        y: (B, D) -- raw network output (before sigmoid/softplus)
        col_idx: column→index mapping
        
    Returns:
        projected_y: (B, D) -- projected output satisfying constraints
    """
    # H1: Non-negativity
    y = torch.relu(y)
    
    # H1: Sum ≤ 1 (mass balance)
    # First clamp individual values to [0, 1] to prevent any single component > 100%
    y = torch.clamp(y, min=0.0, max=1.0)
    
    # Then normalize if sum > 1
    total = y.sum(1, keepdim=True).clamp(min=1e-8)
    y = torch.where(total > 1, y / total, y)
    
    # H2 (sub2 only): Gasoline + Diesel + Wax == Liquid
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
        
        gs = y[:, gs_idx].unsqueeze(1)
        ds = y[:, ds_idx].unsqueeze(1)
        wx = y[:, wx_idx].unsqueeze(1)
        li = y[:, li_idx].unsqueeze(1)
        
        # Normalize to satisfy constraint
        sub_total = gs + ds + wx + 1e-8
        factor = li / sub_total
        
        y[:, gs_idx] = (gs * factor).squeeze(1)
        y[:, ds_idx] = (ds * factor).squeeze(1)
        y[:, wx_idx] = (wx * factor).squeeze(1)
    
    # H3 (sub3 + sub4): BTX + Styrene ≤ Aromatics ≤ Liquid
    if all(k in col_idx for k in ["Aromatics", "Liquid"]):
        aro_idx = col_idx["Aromatics"]
        liq_idx = col_idx["Liquid"]
        
        aro = y[:, aro_idx]
        liq = y[:, liq_idx]
        
        # Lower bound: BTX + Styrene (if they exist)
        lower = torch.zeros_like(aro)
        if "BTX" in col_idx and "Styrene" in col_idx:
            lower = y[:, col_idx["BTX"]] + y[:, col_idx["Styrene"]]
        elif "BTX" in col_idx:
            lower = y[:, col_idx["BTX"]]
        elif "Styrene" in col_idx:
            lower = y[:, col_idx["Styrene"]]
            
        # Apply bounds: lower ≤ Aromatics ≤ Liquid
        aro = torch.clamp(aro, min=lower, max=liq)
        y[:, aro_idx] = aro
    
    return y


def mass_balance_loss(y: torch.Tensor) -> torch.Tensor:
    """
    Compute mass balance penalty for constraint violation.
    
    Args:
        y: (B, D) predicted outputs
        
    Returns:
        loss: scalar mass balance penalty
    """
    total = y.sum(1)
    return torch.mean((total - 1.0) ** 2)


def constraint_violation_loss(y: torch.Tensor, col_idx: Dict[str, int]) -> torch.Tensor:
    """
    Compute penalty for constraint violations.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        
    Returns:
        loss: scalar constraint violation penalty
    """
    loss = torch.tensor(0.0, device=y.device)
    
    # H2 violation (sub2)
    keys_h2 = [
        "Gasoline range hydrocarbons (C5-C12)",
        "Diesel range hydrocarbons (C13-C20)",
        "Wax (>C21)",
        "Liquid"
    ]
    if all(k in col_idx for k in keys_h2):
        gs = y[:, col_idx[keys_h2[0]]]
        ds = y[:, col_idx[keys_h2[1]]]
        wx = y[:, col_idx[keys_h2[2]]]
        li = y[:, col_idx[keys_h2[3]]]
        
        h2_violation = torch.mean((gs + ds + wx - li) ** 2)
        loss += h2_violation
    
    # H3 violation (sub3 + sub4)
    if all(k in col_idx for k in ["Aromatics", "Liquid"]):
        aro = y[:, col_idx["Aromatics"]]
        liq = y[:, col_idx["Liquid"]]
        
        # Upper bound violation
        upper_violation = torch.mean(torch.relu(aro - liq) ** 2)
        loss += upper_violation
        
        # Lower bound violation
        if "BTX" in col_idx and "Styrene" in col_idx:
            lower_bound = y[:, col_idx["BTX"]] + y[:, col_idx["Styrene"]]
            lower_violation = torch.mean(torch.relu(lower_bound - aro) ** 2)
            loss += lower_violation
    
    return loss 