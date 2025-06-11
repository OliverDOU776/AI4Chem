"""
Shared encoder for PC-MG-MoE system.
8-layer MLP with LayerNorm and dropout.
"""

import torch
import torch.nn as nn
from typing import Optional


class SharedEncoder(nn.Module):
    """
    Shared encoder that processes input features and missing masks.
    8-layer MLP with ReLU activations, LayerNorm, and dropout.
    """
    
    def __init__(
        self, 
        in_dim: int = 7, 
        hidden_dim: int = 256, 
        n_layers: int = 8, 
        dropout_p: float = 0.3  # Increased from 0.1 to reduce overfitting
    ):
        """
        Initialize shared encoder.
        
        Args:
            in_dim: input dimension (number of input features)
            hidden_dim: hidden layer dimension
            n_layers: number of layers
            dropout_p: dropout probability
        """
        super().__init__()
        
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        # Build the network layers
        layers = []
        for i in range(n_layers):
            input_size = in_dim if i == 0 else hidden_dim
            
            layers.extend([
                nn.Linear(input_size, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout_p)
            ])
        
        self.net = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder.
        
        Args:
            x: (B, in_dim) input features
            
        Returns:
            z: (B, hidden_dim) encoded features
        """
        return self.net(x)


class MaskedSharedEncoder(nn.Module):
    """
    Variant of SharedEncoder that handles missing values explicitly.
    Uses separate embeddings for missing/present features.
    """
    
    def __init__(
        self,
        in_dim: int = 7,
        hidden_dim: int = 256, 
        n_layers: int = 8,
        dropout_p: float = 0.1
    ):
        super().__init__()
        
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        
        # Value embedding for present features
        self.value_embedding = nn.Linear(in_dim, hidden_dim // 2)
        
        # Mask embedding for missing pattern
        self.mask_embedding = nn.Linear(in_dim, hidden_dim // 2)
        
        # Main encoder layers
        layers = []
        for i in range(n_layers):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout_p)
            ])
        
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with missing value handling.
        
        Args:
            x: (B, in_dim) input features (may contain NaNs)
            mask: (B, in_dim) missing mask (1 for missing, 0 for present)
            
        Returns:
            z: (B, hidden_dim) encoded features
        """
        if mask is None:
            mask = torch.isnan(x).float()
        
        # Replace NaNs with zeros for computation
        x_clean = torch.where(torch.isnan(x), torch.zeros_like(x), x)
        
        # Embed values and mask separately
        value_emb = self.value_embedding(x_clean)
        mask_emb = self.mask_embedding(mask)
        
        # Concatenate embeddings
        z = torch.cat([value_emb, mask_emb], dim=-1)
        
        # Pass through main network
        return self.net(z) 