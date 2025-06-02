"""
Projection layer for PC-MG-MoE system.
Wraps the constraint projection functions.
"""

import torch
import torch.nn as nn
from typing import Dict
import sys
from pathlib import Path

# Add the parent directory to the path to allow absolute imports
sys.path.append(str(Path(__file__).parent.parent))
from rules.hard import project_chem
from rules.soft_constraints import soft_project_chem


class ProjectionLayer(nn.Module):
    """
    Projection layer that enforces hard chemical constraints.
    """
    
    def __init__(self, col_idx: Dict[str, int]):
        """
        Initialize projection layer.
        
        Args:
            col_idx: mapping from column names to indices in output tensor
        """
        super().__init__()
        self.col_idx = col_idx
    
    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Apply chemical constraints to model output.
        
        Args:
            y: (B, D) raw model predictions
            
        Returns:
            y_proj: (B, D) projected predictions satisfying constraints
        """
        return project_chem(y, self.col_idx)


class GradualProjectionLayer(nn.Module):
    """
    Projection layer that gradually enforces constraints during training.
    """
    
    def __init__(self, col_idx: Dict[str, int], warmup_steps: int = 1000):
        """
        Initialize gradual projection layer.
        
        Args:
            col_idx: mapping from column names to indices
            warmup_steps: number of steps to gradually increase projection strength
        """
        super().__init__()
        self.col_idx = col_idx
        self.warmup_steps = warmup_steps
        self.current_step = 0
    
    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Apply constraints with gradual strength increase.
        
        Args:
            y: (B, D) raw model predictions
            
        Returns:
            y_proj: (B, D) projected predictions
        """
        if self.training:
            # Gradually increase projection strength
            alpha = min(self.current_step / self.warmup_steps, 1.0)
            y_proj = project_chem(y, self.col_idx)
            return alpha * y_proj + (1 - alpha) * y
        else:
            # Full projection during evaluation
            return project_chem(y, self.col_idx)
    
    def step(self):
        """Increment training step counter."""
        self.current_step += 1


class LearnableProjectionLayer(nn.Module):
    """
    Projection layer with learnable constraint weights.
    """
    
    def __init__(self, col_idx: Dict[str, int], output_dim: int):
        """
        Initialize learnable projection layer.
        
        Args:
            col_idx: mapping from column names to indices
            output_dim: dimension of output space
        """
        super().__init__()
        self.col_idx = col_idx
        self.output_dim = output_dim
        
        # Learnable weights for constraint enforcement
        self.constraint_weights = nn.Parameter(torch.ones(3))  # H1, H2, H3
        
        # Optional final linear layer for refinement
        self.refinement = nn.Linear(output_dim, output_dim)
    
    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Apply weighted constraints and refinement.
        
        Args:
            y: (B, D) raw model predictions
            
        Returns:
            y_proj: (B, D) projected and refined predictions
        """
        # Apply base projection
        y_proj = project_chem(y, self.col_idx)
        
        # Weighted combination with original predictions
        w1, w2, w3 = torch.sigmoid(self.constraint_weights)
        
        # This is a simplified version - in practice you'd apply weights
        # to specific constraint components
        y_combined = w1 * y_proj + (1 - w1) * y
        
        # Apply refinement layer
        y_refined = self.refinement(y_combined)
        
        return y_refined 