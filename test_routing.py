#!/usr/bin/env python3
"""
Simple test to diagnose the exact routing issue in ChemMoE.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
from model.chem_moe import ChemMoE

def test_routing_logic():
    """Test the routing logic step by step."""
    print("="*60)
    print("DIAGNOSING ROUTING LOGIC")
    print("="*60)
    
    # Load trained model
    model_path = Path("models/joint/best_model.pt")
    if not model_path.exists():
        print("No trained model found!")
        return
        
    model = ChemMoE.from_pretrained(model_path)
    model.eval()
    
    # Create test input
    test_input = torch.tensor([[0.5, 0.3, 0.2, 0.0, 0.0, 450.0, 1.0]], dtype=torch.float32)
    print(f"Test input: {test_input.flatten()}")
    
    with torch.no_grad():
        # Get encoded features
        z = model.encoder(test_input, torch.zeros_like(test_input))
        print(f"Encoded features: {z.flatten()[:5]}... (showing first 5)")
        
        # Get expert outputs
        expert_outputs = []
        for i, expert in enumerate(model.experts):
            out = expert(z)
            expert_outputs.append(out)
            print(f"Expert {i+1} output: {out.flatten()}")
        
        # Get gate outputs
        alpha_hard, alpha_soft = model.gate(z, torch.zeros_like(test_input), training=False)
        print(f"Gate hard: {alpha_hard.flatten()}")
        print(f"Gate soft: {alpha_soft.flatten()}")
        
        # Test the problematic routing logic
        print(f"\nTesting routing logic:")
        y_raw = torch.zeros(1, 9)  # Global output dim
        y_final = torch.zeros(1, 9)
        
        print(f"Expert column indices: {model.exp_cols}")
        
        for i, expert_cols in enumerate(model.exp_cols):
            expert_mask = alpha_hard[:, i] > 0
            print(f"Expert {i+1}: alpha={alpha_hard[0, i]:.4f}, mask={expert_mask.item()}, cols={expert_cols}")
            
            if expert_mask.any():
                # This is the problematic line
                print(f"  Would use expert {i+1} predictions")
                y_final[expert_mask][:, expert_cols] = expert_outputs[i][expert_mask][:, expert_cols]
            else:
                print(f"  Expert {i+1} IGNORED (alpha <= 0)")
        
        print(f"Final aggregated output: {y_final.flatten()}")
        
        # Test alternative routing (weighted average)
        print(f"\nTesting weighted average approach:")
        expert_stack = torch.stack([torch.zeros(1, 9) for _ in range(4)], dim=2)
        for i, expert_cols in enumerate(model.exp_cols):
            expert_stack[0, expert_cols, i] = expert_outputs[i][0, expert_cols]
        
        alpha_expanded = alpha_hard.unsqueeze(1)  # (1, 1, 4)
        y_weighted = (expert_stack * alpha_expanded).sum(dim=2)
        print(f"Weighted average output: {y_weighted.flatten()}")

if __name__ == "__main__":
    test_routing_logic()
