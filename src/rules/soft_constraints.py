"""
Soft constraint enforcement for PC-MG-MoE system.
Implements constraints as penalties rather than hard projections.
"""

import torch
from typing import Dict


def soft_project_chem(y: torch.Tensor, col_idx: Dict[str, int], strength: float = 0.1, ps_mask=None) -> torch.Tensor:
    """
    Soft enforcement of chemical constraints based on the requirements:
    1. Yields ≥ 0 (non-negativity)
    2. Σ mass fractions ≤ 1 (mass balance)
    3. Specific chemical relationships (H2, H3)
    4. Conditional rules for PS and PVC samples
    
    Args:
        y: (B, D) -- raw network output 
        col_idx: column→index mapping
        strength: constraint enforcement strength (0=none, 1=hard)
        ps_mask: Optional (B,) boolean mask for PS samples
        
    Returns:
        projected_y: (B, D) -- soft projected output
    """
    # H1: Non-negativity (always fully enforce this)
    y_pos = torch.relu(y)
    
    # H1: Mass balance - encourage sum ≤ 1 with soft scaling
    if strength > 0:
        total = y_pos.sum(1, keepdim=True)
        # Apply soft scaling when sum > 1
        scale_factor = torch.where(
            total > 1.0, 
            1.0 / (total + 1e-8),  # Scale to sum=1 when needed
            torch.ones_like(total)  # No scaling when sum ≤ 1
        )
        # Mix original and scaled based on strength
        y_scaled = strength * (y_pos * scale_factor) + (1 - strength) * y_pos
    else:
        y_scaled = y_pos
    
    # H2: Gasoline + Diesel + Wax ≈ Liquid (for sub2 data)
    keys_h2 = [
        "Gasoline range hydrocarbons (C5-C12)",
        "Diesel range hydrocarbons (C13-C20)", 
        "Wax (>C21)",
        "Liquid"
    ]
    if all(k in col_idx for k in keys_h2) and strength > 0:
        gs_idx = col_idx[keys_h2[0]]
        ds_idx = col_idx[keys_h2[1]]
        wx_idx = col_idx[keys_h2[2]]
        li_idx = col_idx[keys_h2[3]]
        
        # Soft enforcement: nudge towards balance
        liquid = y_scaled[:, li_idx:li_idx+1]  # Keep dims
        sub_sum = y_scaled[:, gs_idx:gs_idx+1] + y_scaled[:, ds_idx:ds_idx+1] + y_scaled[:, wx_idx:wx_idx+1]
        
        # Strength-weighted adjustment (stronger if large difference)
        imbalance = sub_sum - liquid
        adjustment = torch.sigmoid(strength * 10 * torch.abs(imbalance)) * imbalance
        
        # Apply the adjustment to sub-components - avoid in-place operations
        total_sub = y_scaled[:, gs_idx] + y_scaled[:, ds_idx] + y_scaled[:, wx_idx] + 1e-8
        
        # Create new tensor to avoid in-place modifications
        y_new = y_scaled.clone()
        
        if "Gasoline range hydrocarbons (C5-C12)" in col_idx:
            y_new[:, gs_idx] = torch.clamp(
                y_scaled[:, gs_idx] - adjustment.squeeze() * (y_scaled[:, gs_idx] / total_sub),
                min=0.0
            )
            
        if "Diesel range hydrocarbons (C13-C20)" in col_idx:
            y_new[:, ds_idx] = torch.clamp(
                y_scaled[:, ds_idx] - adjustment.squeeze() * (y_scaled[:, ds_idx] / total_sub),
                min=0.0
            )
            
        if "Wax (>C21)" in col_idx:
            y_new[:, wx_idx] = torch.clamp(
                y_scaled[:, wx_idx] - adjustment.squeeze() * (y_scaled[:, wx_idx] / total_sub),
                min=0.0
            )
            
        y_scaled = y_new
    
    # H3: BTX + Styrene ≤ Aromatics ≤ Liquid (for sub3/sub4 data)
    if "Aromatics" in col_idx and "Liquid" in col_idx and strength > 0:
        aro_idx = col_idx.get("Aromatics", col_idx.get("Aromatics "))  # Handle space in name
        liq_idx = col_idx["Liquid"]
        
        aromatics = y_scaled[:, aro_idx]
        liquid = y_scaled[:, liq_idx]
        
        # Create new tensor to avoid in-place modifications
        y_new = y_scaled.clone()
        
        # Upper bound: Aromatics ≤ Liquid (soft enforcement)
        if torch.any(aromatics > liquid):
            excess = torch.relu(aromatics - liquid)
            y_new[:, aro_idx] = y_scaled[:, aro_idx] - strength * excess
        
        # Lower bound: BTX + Styrene ≤ Aromatics (if they exist)
        if "BTX" in col_idx and "Styrene" in col_idx:
            btx_idx = col_idx["BTX"]
            sty_idx = col_idx["Styrene"]
            btx_sty_sum = y_new[:, btx_idx] + y_new[:, sty_idx]  # Use updated aromatics
            
            if torch.any(btx_sty_sum > y_new[:, aro_idx]):
                deficit = torch.relu(btx_sty_sum - y_new[:, aro_idx])
                y_new[:, aro_idx] = y_new[:, aro_idx] + strength * deficit
                
        y_scaled = y_new
    
    # Conditional rule 1: If sample is PVC → reduce styrene output
    # This would require PVC input to be passed, not implemented without proper inputs
    
    # Conditional rule 2: If sample is PS → encourage aromatics & styrene
    if ps_mask is not None and "Styrene" in col_idx and ("Aromatics" in col_idx or "Aromatics " in col_idx):
        aro_idx = col_idx.get("Aromatics", col_idx.get("Aromatics "))
        sty_idx = col_idx["Styrene"]
        
        # Boost aromatics and styrene for PS samples
        min_value = 0.3  # Minimum value for PS samples
        
        # Only apply to PS samples (where ps_mask is True)
        ps_mask_bool = ps_mask.bool()  # Ensure it's boolean
        
        # Create new tensor to avoid in-place modifications
        y_new = y_scaled.clone()
        
        # Boost aromatics - apply only to PS samples
        if ps_mask_bool.any():
            y_new[ps_mask_bool, aro_idx] = torch.clamp(
                y_scaled[ps_mask_bool, aro_idx], min=min_value
            )
        
        # Boost styrene - apply only to PS samples  
        if ps_mask_bool.any():
            y_new[ps_mask_bool, sty_idx] = torch.clamp(
                y_scaled[ps_mask_bool, sty_idx], min=min_value
            )
            
        y_scaled = y_new
    
    return y_scaled


def constraint_penalty_loss(y: torch.Tensor, col_idx: Dict[str, int], ps_mask=None, pvc_mask=None) -> Dict[str, torch.Tensor]:
    """
    Compute soft penalties for constraint violations.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        ps_mask: Optional (B,) boolean mask for polystyrene samples
        pvc_mask: Optional (B,) boolean mask for PVC samples
        
    Returns:
        penalties: dictionary of penalty terms
    """
    penalties = {}
    
    # Mass balance penalty: encourage sum ≤ 1
    total = y.sum(1)
    penalties['mass_balance'] = torch.mean(torch.relu(total - 1.0) ** 2)
    
    # Non-negativity penalty (should be near zero with relu)
    penalties['non_negativity'] = torch.mean(torch.relu(-y) ** 2)
    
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
        penalties['h2_balance'] = torch.mean((sub_sum - liquid) ** 2)
    else:
        penalties['h2_balance'] = torch.tensor(0.0, device=y.device)
    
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
        
        # Aromatics should be ≤ Liquid
        penalties['h3_upper'] = torch.mean(torch.relu(aro - liq) ** 2)
        
        # BTX + Styrene should be ≤ Aromatics
        if "BTX" in col_idx and "Styrene" in col_idx:
            btx_sty_sum = y[:, col_idx["BTX"]] + y[:, col_idx["Styrene"]]
            penalties['h3_lower'] = torch.mean(torch.relu(btx_sty_sum - aro) ** 2)
        else:
            penalties['h3_lower'] = torch.tensor(0.0, device=y.device)
    else:
        penalties['h3_upper'] = torch.tensor(0.0, device=y.device)
        penalties['h3_lower'] = torch.tensor(0.0, device=y.device)
    
    # Conditional rule 1: If polymer == PVC → forbid styrene
    if pvc_mask is not None and "Styrene" in col_idx:
        sty_idx = col_idx["Styrene"]
        sty_values = y[:, sty_idx]
        
        # Only penalize styrene for PVC samples (where pvc_mask is True)
        pvc_mask_bool = pvc_mask.bool()
        pvc_styrene_penalty = torch.zeros_like(sty_values)
        if pvc_mask_bool.any():
            pvc_styrene_penalty[pvc_mask_bool] = sty_values[pvc_mask_bool]
        penalties['pvc_styrene'] = torch.mean(pvc_styrene_penalty ** 2)
    else:
        penalties['pvc_styrene'] = torch.tensor(0.0, device=y.device)
    
    # Conditional rule 2: If polymer == PS → encourage aromatics & styrene
    if ps_mask is not None and "Styrene" in col_idx:
        sty_idx = col_idx["Styrene"]
        sty_values = y[:, sty_idx]
        
        # Find aromatics index
        aro_idx = None
        if "Aromatics" in col_idx:
            aro_idx = col_idx["Aromatics"]
        elif "Aromatics " in col_idx:
            aro_idx = col_idx["Aromatics "]
            
        # Only penalize low aromatics/styrene for PS samples
        ps_mask_bool = ps_mask.bool()
            
        # Penalty for low styrene in PS samples (should be > 0.3)
        ps_styrene_penalty = torch.zeros_like(sty_values)
        if ps_mask_bool.any():
            ps_styrene_penalty[ps_mask_bool] = torch.relu(0.3 - sty_values[ps_mask_bool])
        penalties['ps_styrene'] = torch.mean(ps_styrene_penalty ** 2)
        
        # Penalty for low aromatics in PS samples (if column exists)
        if aro_idx is not None:
            aro_values = y[:, aro_idx]
            ps_aromatics_penalty = torch.zeros_like(aro_values)
            if ps_mask_bool.any():
                ps_aromatics_penalty[ps_mask_bool] = torch.relu(0.3 - aro_values[ps_mask_bool])
            penalties['ps_aromatics'] = torch.mean(ps_aromatics_penalty ** 2)
        else:
            penalties['ps_aromatics'] = torch.tensor(0.0, device=y.device)
    else:
        penalties['ps_styrene'] = torch.tensor(0.0, device=y.device)
        penalties['ps_aromatics'] = torch.tensor(0.0, device=y.device)
    
    return penalties


def mass_balance_loss(y: torch.Tensor) -> torch.Tensor:
    """
    Compute mass balance penalty.
    
    Args:
        y: (B, D) predicted outputs
        
    Returns:
        loss: scalar mass balance penalty
    """
    total = y.sum(1)
    # Penalize both over and under prediction
    return torch.mean((total - 1.0) ** 2)


def soft_mass_balance_loss(y: torch.Tensor, target_sum: float = 1.0) -> torch.Tensor:
    """
    Soft mass balance loss that allows some flexibility.
    
    Args:
        y: (B, D) predicted outputs
        target_sum: target sum (default 1.0)
        
    Returns:
        loss: scalar soft mass balance penalty
    """
    total = y.sum(1)
    # Use smooth L1 loss for better gradients
    diff = torch.abs(total - target_sum)
    return torch.mean(torch.where(diff < 1.0, 0.5 * diff ** 2, diff - 0.5))
