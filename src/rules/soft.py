"""
Soft chemical penalties for PC-MG-MoE system.
Implements S1-S2 penalties that apply only to PS samples.
"""

import torch
from typing import Dict


def soft_penalty(y: torch.Tensor, col_idx: Dict[str, int], ps_mask: torch.Tensor) -> torch.Tensor:
    """
    Sum S1+S2 penalties, averaged over PS samples.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        ps_mask: (B,) boolean mask for PS samples
        
    Returns:
        penalty: scalar soft penalty (0 if no PS samples)
    """
    if not ps_mask.any():
        return torch.tensor(0.0, device=y.device)
    
    penalty = torch.zeros(y.size(0), device=y.device)
    
    # S1: PS samples should have Styrene ≥ 0.30 * Liquid
    if "Styrene" in col_idx and "Liquid" in col_idx:
        liq = y[:, col_idx["Liquid"]]
        sty = y[:, col_idx["Styrene"]]
        s1_penalty = torch.relu(0.30 * liq - sty)
        penalty += s1_penalty
    
    # S2: PS samples should have Aromatics ≥ 0.50 * Liquid  
    if "Aromatics" in col_idx and "Liquid" in col_idx:
        liq = y[:, col_idx["Liquid"]]
        aro = y[:, col_idx["Aromatics"]]
        s2_penalty = torch.relu(0.50 * liq - aro)
        penalty += s2_penalty
    
    # Return average penalty over PS samples only
    return penalty[ps_mask].mean()


def styrene_penalty(y: torch.Tensor, col_idx: Dict[str, int], ps_mask: torch.Tensor) -> torch.Tensor:
    """
    S1 penalty: PS samples should favor styrene production.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping  
        ps_mask: (B,) boolean mask for PS samples
        
    Returns:
        penalty: scalar S1 penalty
    """
    if not ps_mask.any() or "Styrene" not in col_idx or "Liquid" not in col_idx:
        return torch.tensor(0.0, device=y.device)
    
    liq = y[:, col_idx["Liquid"]]
    sty = y[:, col_idx["Styrene"]]
    
    # Penalty for PS samples with insufficient styrene
    penalty = torch.relu(0.30 * liq - sty)
    return penalty[ps_mask].mean()


def aromatics_penalty(y: torch.Tensor, col_idx: Dict[str, int], ps_mask: torch.Tensor) -> torch.Tensor:
    """
    S2 penalty: PS samples should favor aromatics production.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        ps_mask: (B,) boolean mask for PS samples
        
    Returns:
        penalty: scalar S2 penalty
    """
    if not ps_mask.any() or "Aromatics" not in col_idx or "Liquid" not in col_idx:
        return torch.tensor(0.0, device=y.device)
        
    liq = y[:, col_idx["Liquid"]]
    aro = y[:, col_idx["Aromatics"]]
    
    # Penalty for PS samples with insufficient aromatics
    penalty = torch.relu(0.50 * liq - aro)
    return penalty[ps_mask].mean()


def total_soft_loss(y: torch.Tensor, col_idx: Dict[str, int], ps_mask: torch.Tensor, 
                   lambda_s1: float = 1.0, lambda_s2: float = 1.0) -> torch.Tensor:
    """
    Compute total weighted soft penalty loss.
    
    Args:
        y: (B, D) predicted outputs
        col_idx: column→index mapping
        ps_mask: (B,) boolean mask for PS samples
        lambda_s1: weight for S1 penalty
        lambda_s2: weight for S2 penalty
        
    Returns:
        loss: weighted sum of soft penalties
    """
    s1_loss = styrene_penalty(y, col_idx, ps_mask)
    s2_loss = aromatics_penalty(y, col_idx, ps_mask)
    
    return lambda_s1 * s1_loss + lambda_s2 * s2_loss 