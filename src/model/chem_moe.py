"""
Physics-Calibrated, Missingness-Gated Mixture-of-Experts (PC-MG-MoE) model.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import pandas as pd
from pathlib import Path

from .encoder import SharedEncoder, MaskedSharedEncoder
from .expert import ExpertHead, ExpertEnsemble
from .mas_gate import MASGate
from .projection import ProjectionLayer
from ..io.dataset import get_global_column_mapping, get_expert_column_indices
from ..rules.soft import soft_penalty


class ChemMoE(nn.Module):
    """
    Main PC-MG-MoE model combining all components.
    """
    
    def __init__(
        self,
        input_dim: int = 7,
        encoder_dim: int = 256,
        n_experts: int = 4,
        use_masked_encoder: bool = True,
        expert_out_dims: Optional[List[int]] = None,
        **kwargs
    ):
        """
        Initialize PC-MG-MoE model.
        
        Args:
            input_dim: dimension of input features
            encoder_dim: dimension of shared encoder output
            n_experts: number of experts
            use_masked_encoder: whether to use masked encoder
            expert_out_dims: output dimensions for each expert
            **kwargs: additional arguments
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.encoder_dim = encoder_dim
        self.n_experts = n_experts
        
        # Get global column mapping and expert column indices
        self.col_idx = get_global_column_mapping()
        self.exp_cols = get_expert_column_indices()
        self.global_output_dim = len(self.col_idx)
        
        # Default expert output dimensions if not provided
        if expert_out_dims is None:
            expert_out_dims = [len(cols) for cols in self.exp_cols]
        
        # Initialize components
        if use_masked_encoder:
            self.encoder = MaskedSharedEncoder(
                in_dim=input_dim,
                hidden_dim=encoder_dim,
                **kwargs
            )
        else:
            self.encoder = SharedEncoder(
                in_dim=input_dim,
                hidden_dim=encoder_dim,
                **kwargs
            )
        
        # Create expert heads
        self.experts = nn.ModuleList([
            ExpertHead(encoder_dim, out_dim)
            for out_dim in expert_out_dims
        ])
        
        # MAS-Gate for routing
        self.gate = MASGate(
            encoder_dim=encoder_dim,
            input_dim=input_dim,
            n_experts=n_experts,
            **kwargs
        )
        
        # Projection layer for constraints
        self.projector = ProjectionLayer(self.col_idx)
        
        # Store expert output dimensions
        self.expert_out_dims = expert_out_dims
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        ps_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through PC-MG-MoE.
        
        Args:
            x: (B, input_dim) input features
            mask: (B, input_dim) missing value mask
            ps_mask: (B,) polystyrene sample mask
            
        Returns:
            y: (B, global_output_dim) final predictions
            alpha_soft: (B, n_experts) soft routing weights
        """
        batch_size = x.size(0)
        
        # Create missing mask if not provided
        if mask is None:
            mask = torch.isnan(x).float()
        
        # Replace NaNs with zeros for encoder
        x_clean = torch.where(torch.isnan(x), torch.zeros_like(x), x)
        
        # Encode features
        if isinstance(self.encoder, MaskedSharedEncoder):
            z = self.encoder(x_clean, mask)
        else:
            z = self.encoder(x_clean)
        
        # Route through gate
        alpha_hard, alpha_soft = self.gate(z, mask, self.training)
        
        # Get expert outputs and aggregate
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            # Get expert prediction
            expert_pred = expert(z)  # (B, expert_out_dim)
            
            # Create full-dimensional output filled with NaN
            full_output = torch.full(
                (batch_size, self.global_output_dim),
                float('nan'),
                device=x.device,
                dtype=x.dtype
            )
            
            # Fill in the columns this expert predicts
            expert_col_indices = self.exp_cols[i]
            full_output[:, expert_col_indices] = expert_pred
            
            expert_outputs.append(full_output)
        
        # Stack expert outputs and weight by routing
        expert_stack = torch.stack(expert_outputs, dim=2)  # (B, global_output_dim, n_experts)
        
        # Weighted aggregation
        alpha_expanded = alpha_hard.unsqueeze(1)  # (B, 1, n_experts)
        y_raw = (expert_stack * alpha_expanded).sum(dim=2)  # (B, global_output_dim)
        
        # Handle NaN values in aggregation
        # For each output dimension, use the prediction from the expert that predicts it
        # and has non-zero routing weight
        y_final = torch.zeros_like(y_raw)
        for i, expert_cols in enumerate(self.exp_cols):
            # Get samples routed to this expert
            expert_mask = alpha_hard[:, i] > 0  # (B,)
            if expert_mask.any():
                # Use this expert's predictions for its columns
                y_final[expert_mask, expert_cols] = expert_outputs[i][expert_mask, expert_cols]
        
        # Apply chemical constraints
        y_projected = self.projector(y_final)
        
        return y_projected, alpha_soft
    
    def compute_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        alpha_soft: torch.Tensor,
        ps_mask: Optional[torch.Tensor] = None,
        lambda_mse: float = 1.0,
        lambda_soft: float = 0.1,
        lambda_balance: float = 0.01
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss including MSE, soft penalties, and routing loss.
        
        Args:
            y_pred: (B, D) predicted outputs
            y_true: (B, D) true outputs
            alpha_soft: (B, n_experts) soft routing weights
            ps_mask: (B,) polystyrene sample mask
            lambda_mse: weight for MSE loss
            lambda_soft: weight for soft penalty loss
            lambda_balance: weight for load balancing loss
            
        Returns:
            losses: dictionary of loss components
        """
        losses = {}
        
        # MSE loss (ignore NaN targets)
        valid_mask = ~torch.isnan(y_true)
        mse_loss = ((y_pred[valid_mask] - y_true[valid_mask]) ** 2).mean()
        losses['mse'] = lambda_mse * mse_loss
        
        # Soft penalty loss for PS samples
        if ps_mask is not None:
            soft_loss = soft_penalty(y_pred, self.col_idx, ps_mask)
            losses['soft'] = lambda_soft * soft_loss
        else:
            losses['soft'] = torch.tensor(0.0, device=y_pred.device)
        
        # Load balancing loss
        balance_loss = self.gate.compute_load_balance_loss(alpha_soft)
        losses['balance'] = lambda_balance * balance_loss
        
        # Total loss
        losses['total'] = sum(losses.values())
        
        return losses
    
    def predict(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Make predictions on a DataFrame.
        
        Args:
            df: DataFrame with input columns
            
        Returns:
            predictions: DataFrame with predicted output columns
            metadata: dictionary with routing information
        """
        self.eval()
        
        # Prepare input tensor
        input_cols = list(df.columns[:self.input_dim])
        X = torch.tensor(df[input_cols].values, dtype=torch.float32)
        
        with torch.no_grad():
            y_pred, alpha_soft = self.forward(X)
        
        # Convert to DataFrame
        output_col_names = list(self.col_idx.keys())
        pred_df = pd.DataFrame(
            y_pred.numpy(),
            columns=output_col_names,
            index=df.index
        )
        
        # Prepare metadata
        metadata = {
            'routing_weights': alpha_soft.numpy(),
            'expert_assignments': alpha_soft.argmax(dim=1).numpy(),
            'routing_entropy': -(alpha_soft * torch.log(alpha_soft + 1e-8)).sum(dim=1).numpy()
        }
        
        return pred_df, metadata
    
    @classmethod
    def from_pretrained(cls, model_path: Path, **kwargs) -> 'ChemMoE':
        """
        Load a pre-trained model.
        
        Args:
            model_path: path to saved model
            **kwargs: additional arguments for model initialization
            
        Returns:
            model: loaded ChemMoE model
        """
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Extract model configuration
        config = checkpoint.get('config', {})
        config.update(kwargs)
        
        # Initialize model
        model = cls(**config)
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model
    
    def save_pretrained(self, model_path: Path, config: Optional[Dict] = None):
        """
        Save the model with configuration.
        
        Args:
            model_path: path to save model
            config: model configuration dictionary
        """
        if config is None:
            config = {
                'input_dim': self.input_dim,
                'encoder_dim': self.encoder_dim,
                'n_experts': self.n_experts,
                'expert_out_dims': self.expert_out_dims
            }
        
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': config,
            'col_idx': self.col_idx,
            'exp_cols': self.exp_cols
        }
        
        torch.save(checkpoint, model_path) 