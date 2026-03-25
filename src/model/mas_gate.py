"""
Missingness-Aware Selective Gate (MAS-Gate) for PC-MG-MoE system.
Routes samples to experts based on encoded features and missing value patterns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class MASGate(nn.Module):
    """
    Missingness-Aware Selective Gate
    • Input: [z_shared || missing_mask(7-d)]
    • Output: α_soft (B,4) continuous weights
              α_hard (B,4) straight-through top-k (k=1)
    """
    
    def __init__(
        self, 
        encoder_dim: int = 256,
        input_dim: int = 7,
        n_experts: int = 4,
        top_k: int = 1,
        temperature: float = 2.0,  # Increased from 1.0 to make routing softer
        hidden_dim: int = 128
    ):
        """
        Initialize MAS-Gate.
        
        Args:
            encoder_dim: dimension of encoded features
            input_dim: dimension of input features (for missing mask)
            n_experts: number of experts
            top_k: number of experts to select (1 for hard routing)
            temperature: softmax temperature for smoothing
            hidden_dim: hidden dimension for gate network
        """
        super().__init__()
        
        self.encoder_dim = encoder_dim
        self.input_dim = input_dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.temperature = temperature
        
        # Gate network: takes [encoded_features || missing_mask]
        gate_input_dim = encoder_dim + input_dim
        
        self.gate_net = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_experts)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        z: torch.Tensor, 
        mask: torch.Tensor, 
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MAS-Gate.
        
        Args:
            z: (B, encoder_dim) encoded features from shared encoder
            mask: (B, input_dim) missing value mask (1 for missing, 0 for present)
            training: whether in training mode
            
        Returns:
            alpha_hard: (B, n_experts) hard routing weights (straight-through)
            alpha_soft: (B, n_experts) soft routing weights
        """
        # Concatenate encoded features and missing mask
        gate_input = torch.cat([z, mask], dim=1)
        
        # Compute gate logits
        gate_logits = self.gate_net(gate_input)
        
        # Soft routing weights
        alpha_soft = F.softmax(gate_logits / self.temperature, dim=1)
        
        if not training:
            # During inference, return soft weights
            return alpha_soft, alpha_soft
        
        # Hard routing with straight-through gradient estimator
        if self.top_k == 1:
            # Select top expert
            hard_indices = alpha_soft.argmax(dim=1, keepdim=True)
            alpha_hard = torch.zeros_like(alpha_soft)
            alpha_hard.scatter_(1, hard_indices, 1.0)
        else:
            # Select top-k experts
            _, top_indices = alpha_soft.topk(self.top_k, dim=1)
            alpha_hard = torch.zeros_like(alpha_soft)
            alpha_hard.scatter_(1, top_indices, 1.0 / self.top_k)
        
        # Straight-through estimator: forward uses hard, backward uses soft
        alpha = alpha_hard.detach() - alpha_soft.detach() + alpha_soft
        
        return alpha, alpha_soft
    
    def compute_load_balance_loss(self, alpha_soft: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage uniform expert usage.
        
        Args:
            alpha_soft: (B, n_experts) soft routing weights
            
        Returns:
            loss: scalar load balance loss
        """
        # Average routing weight per expert
        expert_usage = alpha_soft.mean(dim=0)
        
        # Encourage uniform distribution (entropy maximization)
        uniform_target = torch.ones_like(expert_usage) / self.n_experts
        
        # KL divergence from uniform distribution
        kl_loss = F.kl_div(
            torch.log(expert_usage + 1e-8),
            uniform_target,
            reduction='sum'
        )
        
        return kl_loss
    
    def compute_entropy_loss(self, alpha_soft: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy loss to encourage exploration.
        
        Args:
            alpha_soft: (B, n_experts) soft routing weights
            
        Returns:
            loss: scalar entropy loss (negative entropy)
        """
        # Compute entropy for each sample
        entropy = -(alpha_soft * torch.log(alpha_soft + 1e-8)).sum(dim=1)
        
        # Return negative entropy (we want to maximize entropy)
        return -entropy.mean()
    
    def get_expert_assignment(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        Get the assigned expert index for each sample.
        
        Args:
            alpha: (B, n_experts) routing weights
            
        Returns:
            assignments: (B,) expert indices
        """
        return alpha.argmax(dim=1)


class AdaptiveMASGate(MASGate):
    """
    Adaptive version of MAS-Gate that adjusts temperature during training.
    """
    
    def __init__(
        self,
        encoder_dim: int = 256,
        input_dim: int = 7,
        n_experts: int = 4,
        top_k: int = 1,
        initial_temperature: float = 2.0,
        final_temperature: float = 0.5,
        hidden_dim: int = 128
    ):
        super().__init__(
            encoder_dim=encoder_dim,
            input_dim=input_dim,
            n_experts=n_experts,
            top_k=top_k,
            temperature=initial_temperature,
            hidden_dim=hidden_dim
        )
        
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.current_step = 0
    
    def update_temperature(self, step: int, total_steps: int):
        """Update temperature based on training progress."""
        progress = min(step / total_steps, 1.0)
        self.temperature = self.initial_temperature * (1 - progress) + \
                          self.final_temperature * progress
        self.current_step = step 