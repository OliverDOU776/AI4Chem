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
import sys
from pathlib import Path

# Add the parent directory to the path to allow absolute imports
src_path = str(Path(__file__).parent.parent)
if src_path not in sys.path:
    sys.path.append(src_path)

from data_io.dataset import get_global_column_mapping, get_expert_column_indices
from rules.soft import soft_penalty
from rules.soft_constraints import soft_project_chem, constraint_penalty_loss
from rules.adaptive_constraints import hierarchical_constraint_loss, adaptive_constraint_weights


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
        gate_input_dim: Optional[int] = None,
        expert_activation: str = "sigmoid",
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
        self.gate_input_dim = gate_input_dim or input_dim
        
        # Get global column mapping and expert column indices
        self.col_idx = get_global_column_mapping()
        self.exp_cols = get_expert_column_indices()
        self.global_output_dim = len(self.col_idx)
        
        # Default expert output dimensions if not provided
        if expert_out_dims is None:
            expert_out_dims = [len(cols) for cols in self.exp_cols]
        
        # Filter kwargs for different components
        encoder_kwargs = {k: v for k, v in kwargs.items() if k in ['n_layers', 'dropout_p']}
        gate_kwargs = {k: v for k, v in kwargs.items() if k in ['top_k', 'temperature', 'hidden_dim']}
        
        # Initialize components
        if use_masked_encoder:
            self.encoder = MaskedSharedEncoder(
                in_dim=input_dim,
                hidden_dim=encoder_dim,
                **encoder_kwargs
            )
        else:
            self.encoder = SharedEncoder(
                in_dim=input_dim,
                hidden_dim=encoder_dim,
                **encoder_kwargs
            )
        
        # Create expert heads
        self.experts = nn.ModuleList(
            [
                ExpertHead(encoder_dim, out_dim, activation=expert_activation)
                for out_dim in expert_out_dims
            ]
        )
        
        # MAS-Gate for routing
        self.gate = MASGate(
            encoder_dim=encoder_dim,
            input_dim=self.gate_input_dim,
            n_experts=n_experts,
            **gate_kwargs
        )
        
        # Projection layer for constraints
        self.projector = ProjectionLayer(self.col_idx)
        
        # Store expert output dimensions
        self.expert_out_dims = expert_out_dims
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        ps_mask: Optional[torch.Tensor] = None,
        gate_mask: Optional[torch.Tensor] = None,
        alpha_override: Optional[torch.Tensor] = None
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
        # Store x for constraint handling in compute_loss
        self.last_x = x
        
        batch_size = x.size(0)
        
        # Create missing mask if not provided
        if mask is None:
            mask = torch.isnan(x).float()

        if gate_mask is None:
            gate_mask = mask

        if gate_mask.shape[1] != self.gate_input_dim:
            raise ValueError(
                f"gate_mask has dim {gate_mask.shape[1]}, expected {self.gate_input_dim}"
            )
        
        # Replace NaNs with zeros for encoder
        x_clean = torch.where(torch.isnan(x), torch.zeros_like(x), x)
        
        # Encode features
        if isinstance(self.encoder, MaskedSharedEncoder):
            z = self.encoder(x_clean, mask)
        else:
            z = self.encoder(x_clean)
        
        # Route through gate (or use override)
        if alpha_override is not None:
            alpha_soft = alpha_override
            alpha_hard = alpha_override
        else:
            alpha_hard, alpha_soft = self.gate(z, gate_mask, self.training)
        
        # Get expert outputs and aggregate
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            # Get expert prediction
            expert_pred = expert(z)  # (B, expert_out_dim)
            
            # Create full-dimensional output filled with zeros
            full_output = torch.zeros(
                (batch_size, self.global_output_dim),
                device=x.device,
                dtype=x.dtype
            )
            
            # Fill in the columns this expert predicts
            expert_col_indices = self.exp_cols[i]
            full_output[:, expert_col_indices] = expert_pred
            
            expert_outputs.append(full_output)
        
        # Stack expert outputs and weight by routing
        expert_stack = torch.stack(expert_outputs, dim=2)  # (B, global_output_dim, n_experts)
        
        # Weighted aggregation using soft routing weights
        alpha_expanded = alpha_soft.unsqueeze(1)  # (B, 1, n_experts) - use soft weights
        y_final = (expert_stack * alpha_expanded).sum(dim=2)  # (B, global_output_dim)
        
        # Apply chemical constraints with appropriate strength
        # Higher strength during inference, moderate during training
        strength = 0.95 if not self.training else 0.5
        
        # Extract PS mask from PS values if not provided
        if ps_mask is None:
            # PS is the 3rd input feature (index 2)
            ps_col_idx = 2
            ps_mask = x[:, ps_col_idx] > 0
        
        # Store the input for later constraint calculations
        self.last_x = x

        # Don't apply soft projection - let model learn directly
        # The Sigmoid activation already constrains to [0,1]
        y_projected = y_final

        return y_projected, alpha_soft
    
    def compute_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        alpha_soft: torch.Tensor,
        ps_mask: Optional[torch.Tensor] = None,
        lambda_mse: float = 1.0,
        lambda_soft: float = 0.1,
        lambda_balance: float = 0.01,
        lambda_constraints: float = 0.1,
        mse_mode: str = "entry"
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
            lambda_constraints: weight for chemical constraints
            
        Returns:
            losses: dictionary of loss components
        """
        losses = {}
        
        # MSE loss (ignore NaN targets)
        valid_mask = ~torch.isnan(y_true)
        if mse_mode == "target":
            per_target_losses = []
            for idx in range(y_true.shape[1]):
                mask_t = valid_mask[:, idx]
                if mask_t.any():
                    per_target_losses.append(
                        ((y_pred[mask_t, idx] - y_true[mask_t, idx]) ** 2).mean()
                    )
            if per_target_losses:
                mse_loss = torch.stack(per_target_losses).mean()
            else:
                mse_loss = torch.tensor(0.0, device=y_true.device)
        else:
            mse_loss = ((y_pred[valid_mask] - y_true[valid_mask]) ** 2).mean()
        losses['mse'] = lambda_mse * mse_loss
        
        # No separate soft penalty needed - now handled in constraint_penalty_loss
        
        # Load balancing loss
        balance_loss = self.gate.compute_load_balance_loss(alpha_soft)
        losses['balance'] = lambda_balance * balance_loss
        
        # Extract PVC mask if available
        pvc_mask = None
        if hasattr(self, 'last_x') and self.last_x is not None:
            # PVC is the 4th input (index 3)
            pvc_col_idx = 3
            pvc_mask = self.last_x[:, pvc_col_idx] > 0
            
            # Make sure PS mask is also derived from input if not provided
            if ps_mask is None:
                ps_col_idx = 2
                ps_mask = self.last_x[:, ps_col_idx] > 0
        
        # Use hierarchical constraint loss with adaptive weights (balanced for stability)
        base_weights = {
            'mass_balance': 0.05,    # Moderate weight to enforce sum ≤ 1
            'non_negativity': 0.05,  # Moderate weight to enforce non-negative yields  
            'h2_balance': 0.02,      # Lower weight for component balance
            'h3_upper': 0.1,         # Higher weight to prevent liquid > 100%
            'h3_lower': 0.02,        # Lower weight for lower bound
            'pvc_styrene': 0.05,     # Conditional rule enforcement
            'ps_styrene': 0.02,      # Conditional rule enforcement
            'ps_aromatics': 0.02     # Conditional rule enforcement
        }
        
        # Scale weights based on constraint importance * lambda_constraints
        scaled_weights = {k: v * lambda_constraints for k, v in base_weights.items()}
        
        constraint_loss, constraint_penalties = hierarchical_constraint_loss(
            y_pred, self.col_idx,
            ps_mask=ps_mask,
            pvc_mask=pvc_mask,
            weights=scaled_weights
        )
        
        losses['constraints'] = constraint_loss
        
        # Add individual constraint components for monitoring
        for name, penalty in constraint_penalties.items():
            losses[f'constraint_{name}'] = penalty
            
        # Total loss
        losses['total'] = losses['mse'] + losses['constraints'] + losses['balance']
        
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
