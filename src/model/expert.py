"""
Expert heads for PC-MG-MoE system.
Each expert specializes in predicting outputs for one sub-dataset.
"""

import torch
import torch.nn as nn
from typing import List


class ExpertHead(nn.Module):
    """
    Single expert head for predicting specific output columns.
    3-layer MLP with ReLU activations.
    """
    
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        activation: str = "sigmoid",
    ):
        """
        Initialize expert head.
        
        Args:
            in_dim: input dimension (from shared encoder)
            out_dim: output dimension (number of columns this expert predicts)
            hidden_dim: hidden layer dimension
        """
        super().__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.activation = activation
        
        layers = [
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        ]

        if activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif activation == "linear":
            pass
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Initialize final layer with smaller values
        with torch.no_grad():
            final_layer = self.mlp[-1]
            if isinstance(final_layer, nn.Sigmoid):
                final_layer = self.mlp[-2]
            if hasattr(final_layer, "bias") and final_layer.bias is not None:
                final_layer.bias.data.fill_(0.0)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            # Use Kaiming initialization for ReLU activations
            torch.nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert head.
        
        Args:
            z: (B, in_dim) encoded features from shared encoder
            
        Returns:
            output: (B, out_dim) raw predictions for this expert's columns
        """
        return self.mlp(z)


class ExpertEnsemble(nn.Module):
    """
    Collection of four expert heads with different output dimensions.
    """
    
    def __init__(self, encoder_dim: int = 256, hidden_dim: int = 256):
        """
        Initialize expert ensemble.
        
        Args:
            encoder_dim: dimension of shared encoder output
            hidden_dim: hidden dimension for expert MLPs
        """
        super().__init__()
        
        # Output dimensions for each expert (sub1, sub2, sub3, sub4)
        expert_out_dims = [3, 4, 2, 3]
        
        self.experts = nn.ModuleList([
            ExpertHead(encoder_dim, out_dim, hidden_dim) 
            for out_dim in expert_out_dims
        ])
        
        self.expert_out_dims = expert_out_dims
    
    def forward(self, z: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass through all experts.
        
        Args:
            z: (B, encoder_dim) encoded features
            
        Returns:
            outputs: list of (B, out_dim_i) tensors for each expert
        """
        return [expert(z) for expert in self.experts]
    
    def get_expert_outputs(self, z: torch.Tensor, expert_idx: int) -> torch.Tensor:
        """
        Get output from a specific expert.
        
        Args:
            z: (B, encoder_dim) encoded features
            expert_idx: index of expert to use (0-3)
            
        Returns:
            output: (B, out_dim) predictions from specified expert
        """
        return self.experts[expert_idx](z)


class AdaptiveExpertHead(nn.Module):
    """
    Adaptive expert head that can adjust its complexity based on data.
    """
    
    def __init__(
        self, 
        in_dim: int, 
        out_dim: int, 
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout_p: float = 0.1
    ):
        """
        Initialize adaptive expert head.
        
        Args:
            in_dim: input dimension
            out_dim: output dimension
            hidden_dim: hidden layer dimension
            n_layers: number of hidden layers
            dropout_p: dropout probability
        """
        super().__init__()
        
        layers = []
        for i in range(n_layers):
            input_size = in_dim if i == 0 else hidden_dim
            output_size = hidden_dim if i < n_layers - 1 else out_dim
            
            layers.append(nn.Linear(input_size, output_size))
            
            if i < n_layers - 1:  # No activation after last layer
                layers.extend([
                    nn.ReLU(),
                    nn.Dropout(dropout_p)
                ])
        
        self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass through adaptive expert."""
        return self.mlp(z) 
