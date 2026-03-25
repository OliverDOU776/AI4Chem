"""
Complete training pipeline for PC-MG-MoE system.
Runs all four stages: pretraining, expert training, gate training, and joint fine-tuning.
"""

import subprocess
import sys
from pathlib import Path
import argparse
import time


def run_command(cmd: list, description: str):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"STAGE: {description}")
    print(f"{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    
    start_time = time.time()
    
    # Set up environment with proper Python path
    import os
    env = os.environ.copy()
    current_dir = Path(__file__).parent.parent.absolute()  # Get AI4Chem root directory
    env['PYTHONPATH'] = str(current_dir / 'src')
    
    # Change to the project root directory
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(current_dir), env=env)
    end_time = time.time()
    
    if result.returncode != 0:
        print(f"ERROR in {description}:")
        print(result.stderr)
        sys.exit(1)
    else:
        print(f"SUCCESS: {description} completed in {end_time - start_time:.1f} seconds")
        if result.stdout:
            print("Output:")
            print(result.stdout[-1000:])  # Show last 1000 chars
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Complete PC-MG-MoE training pipeline")
    parser.add_argument("--output_dir", type=str, default="models", help="Base output directory")
    parser.add_argument("--epochs_pretrain", type=int, default=100, help="Pretraining epochs")
    parser.add_argument("--epochs_expert", type=int, default=100, help="Expert training epochs")
    parser.add_argument("--epochs_gate", type=int, default=100, help="Gate training epochs")
    parser.add_argument("--epochs_joint", type=int, default=100, help="Joint training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr_pretrain", type=float, default=5e-4, help="Pretraining learning rate")
    parser.add_argument("--lr_expert", type=float, default=5e-4, help="Expert learning rate")
    parser.add_argument("--lr_gate", type=float, default=5e-4, help="Gate learning rate")
    parser.add_argument("--lr_joint", type=float, default=1e-4, help="Joint learning rate")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=10, help="Number of encoder layers")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip_pretrain", action="store_true", help="Skip pretraining stage")
    parser.add_argument("--skip_expert", action="store_true", help="Skip expert training stage")
    parser.add_argument("--skip_gate", action="store_true", help="Skip gate training stage")
    parser.add_argument("--skip_joint", action="store_true", help="Skip joint training stage")
    
    args = parser.parse_args()
    
    # Setup paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pretrain_dir = output_dir / "pretrain"
    experts_dir = output_dir / "experts"
    gate_dir = output_dir / "gate"
    joint_dir = output_dir / "joint"
    
    print("PC-MG-MoE Complete Training Pipeline")
    print(f"Output directory: {output_dir}")
    print(f"Configuration: {args}")
    
    # Stage 0: Pretraining
    if not args.skip_pretrain:
        pretrain_cmd = [
            sys.executable, "src/train_pretrain.py",
            "--data_path", "data/raw/all.xlsx",
            "--output_dir", str(pretrain_dir),
            "--epochs", str(args.epochs_pretrain),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr_pretrain),
            "--hidden_dim", str(args.hidden_dim),
            "--n_layers", str(args.n_layers),
            "--weight_decay", str(args.weight_decay),
            "--seed", str(args.seed)
        ]
        run_command(pretrain_cmd, "Stage 0: Encoder Pretraining")
    else:
        print("Skipping pretraining stage")
    
    # Stage 1: Expert Training
    if not args.skip_expert:
        expert_cmd = [
            sys.executable, "src/train_expert.py",
            "--encoder_path", str(pretrain_dir / "pretrained_encoder.pt"),
            "--output_dir", str(experts_dir),
            "--epochs", str(args.epochs_expert),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr_expert),
            "--hidden_dim", str(args.hidden_dim),
            "--n_layers", str(args.n_layers),
            "--weight_decay", str(args.weight_decay),
            "--seed", str(args.seed)
        ]
        run_command(expert_cmd, "Stage 1: Expert Training")
    else:
        print("Skipping expert training stage")
    
    # Stage 2: Gate Training
    if not args.skip_gate:
        gate_cmd = [
            sys.executable, "src/train_gate.py",
            "--encoder_path", str(pretrain_dir / "pretrained_encoder.pt"),
            "--experts_dir", str(experts_dir),
            "--output_dir", str(gate_dir),
            "--epochs", str(args.epochs_gate),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr_gate),
            "--hidden_dim", str(args.hidden_dim),
            "--n_layers", str(args.n_layers),
            "--weight_decay", str(args.weight_decay),
            "--seed", str(args.seed)
        ]
        run_command(gate_cmd, "Stage 2: Gate Training")
    else:
        print("Skipping gate training stage")
    
    # Stage 3: Joint Fine-tuning
    if not args.skip_joint:
        joint_cmd = [
            sys.executable, "src/train_joint.py",
            "--encoder_path", str(pretrain_dir / "pretrained_encoder.pt"),
            "--experts_dir", str(experts_dir),
            "--gate_path", str(gate_dir / "best_gate.pt"),
            "--output_dir", str(joint_dir),
            "--epochs", str(args.epochs_joint),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr_joint),
            "--hidden_dim", str(args.hidden_dim),
            "--n_layers", str(args.n_layers),
            "--weight_decay", str(args.weight_decay),
            "--seed", str(args.seed)
        ]
        run_command(joint_cmd, "Stage 3: Joint Fine-tuning")
    else:
        print("Skipping joint training stage")
    
    print(f"\n{'='*60}")
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Final model saved at: {joint_dir / 'best_model.pt'}")
    print(f"Training curves: {joint_dir / 'training_curves.png'}")
    print(f"Routing analysis: {joint_dir / 'routing_analysis.png'}")
    
    print("\nTo test the model, run:")
    print(f"python src/demo.py --model_path {joint_dir / 'best_model.pt'}")
    
    print("\nModel files:")
    for stage_dir in [pretrain_dir, experts_dir, gate_dir, joint_dir]:
        if stage_dir.exists():
            print(f"  {stage_dir}/")
            for file in stage_dir.glob("*.pt"):
                print(f"    {file.name}")


if __name__ == "__main__":
    main() 