# **Physics-Calibrated, Missingness-Gated Mixture-of-Experts (PC-MG-MoE)**

This repository implements a **Physics-Calibrated, Missingness-Gated Mixture-of-Experts (PC-MG-MoE)** system for polymer-pyrolysis yield prediction. The system combines domain knowledge with advanced machine learning techniques to handle missing values and enforce chemical constraints.

## 🏗️ Architecture

```
          ┌───────── Shared Encoder (8 layers MLP + LayerNorm) ─────────┐
 (X, M) ──►  Z_shared                 │                                │
          │                          ▼                                ▼
          │                  Mask-Aware Gate G(Z, M)          (straight-through top-k)
          │                          │                                │
          └──► α ∈ ℝ⁴ ──┬──w₁*E₁(Z)     w₂*E₂(Z)   w₃*E₃(Z)   w₄*E₄(Z) ─┘
                                    ▼
                        Concatenate / Missing-Aware Merge
                                    ▼
                       Constraint Projection Layer (H1–H3)
                                    ▼
                          ŷ  (full 10-dim output vector)
```

## 📊 Dataset Structure

The system works with polymer pyrolysis data organized in sub-datasets:

| Dataset | Input Columns (7) | Output Columns | Description |
|---------|------------------|----------------|-------------|
| **sub1.xlsx** | PE, PP, PS, PVC, OTHER, Temp, Catalyst | Liquid, Gas, Solid | Basic product phases |
| **sub2.xlsx** | PE, PP, PS, PVC, OTHER, Temp, Catalyst | Liquid, Gasoline, Diesel, Wax | Liquid fraction breakdown |
| **sub3.xlsx** | PE, PP, PS, PVC, OTHER, Temp, Catalyst | Liquid, Aromatics | Aromatic compounds |
| **sub4.xlsx** | PE, PP, PS, PVC, OTHER, Temp, Catalyst | Liquid, BTX, Styrene | Specific aromatics |

## 🧪 Chemical Constraints

### Hard Constraints (H1-H3)
- **H1**: Non-negativity and mass balance (∑y ≤ 1)
- **H2**: Gasoline + Diesel + Wax = Liquid (sub2 only)
- **H3**: BTX + Styrene ≤ Aromatics ≤ Liquid (sub3, sub4)

### Soft Constraints (S1-S2, PS samples only)
- **S1**: Styrene ≥ 0.30 × Liquid
- **S2**: Aromatics ≥ 0.50 × Liquid

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd AI4Chem

# Install dependencies
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
# Install required packages
pip install --upgrade pip
pip install -r requirements.txt
```

### Training the Complete Model

```bash
# Run the complete 4-stage training pipeline
python src/train_all.py --epochs_pretrain 10 --epochs_expert 50 --epochs_gate 30 --epochs_joint 100

# Or run individual stages
python src/train_pretrain.py    # Stage 0: Encoder pretraining
python src/train_expert.py      # Stage 1: Expert training
python src/train_gate.py        # Stage 2: Gate training
python src/train_joint.py       # Stage 3: Joint fine-tuning
```

### Making Predictions

```bash
# Use the demo script
python src/demo.py --model_path models/joint/best_model.pt

# Or use the API
from src.model.chem_moe import ChemMoE
import pandas as pd

model = ChemMoE.from_pretrained("models/joint/best_model.pt")
df = pd.read_csv("your_input.csv")  # 7 input columns
predictions, metadata = model.predict(df)
```

## 📁 Project Structure

```
.
├── data/
│   ├── raw/                    # Excel data files (sub1-4.xlsx, all.xlsx)
│   └── README.md              # Data documentation
├── src/
│   ├── io/                    # Data loading utilities
│   │   ├── dataset.py         # Dataset classes and loaders
│   │   └── __init__.py
│   ├── rules/                 # Chemical constraints
│   │   ├── hard.py           # Hard constraints (H1-H3)
│   │   ├── soft.py           # Soft penalties (S1-S2)
│   │   └── __init__.py
│   ├── model/                 # Neural network components
│   │   ├── encoder.py        # Shared encoder
│   │   ├── expert.py         # Expert heads
│   │   ├── mas_gate.py       # Missingness-Aware Selective Gate
│   │   ├── projection.py     # Constraint projection layer
│   │   ├── chem_moe.py       # Main PC-MG-MoE model
│   │   └── __init__.py
│   ├── train_pretrain.py     # Stage 0: Pretraining
│   ├── train_expert.py       # Stage 1: Expert training
│   ├── train_gate.py         # Stage 2: Gate training
│   ├── train_joint.py        # Stage 3: Joint fine-tuning
│   ├── train_all.py          # Complete pipeline
│   ├── demo.py               # Inference demo
│   └── utils.py              # Common utilities
├── models/                    # Saved models (created during training)
├── fig/                      # Generated figures
├── reports/                  # Analysis reports
├── tests/                    # Unit tests
└── requirements.txt          # Dependencies
```

## 🎯 Training Stages

### Stage 0: Encoder Pretraining
- **Objective**: Learn robust feature representations
- **Method**: Masked feature reconstruction (15% masking)
- **Duration**: ~20 epochs
- **Output**: `models/pretrain/pretrained_encoder.pt`

### Stage 1: Expert Training
- **Objective**: Train specialized experts for each sub-dataset
- **Method**: Freeze encoder, train expert heads with constraint penalties
- **Duration**: ~100 epochs per expert
- **Output**: `models/experts/expert_*/best_expert.pt`

### Stage 2: Gate Training
- **Objective**: Learn optimal sample routing
- **Method**: Freeze encoder + experts, train MAS-Gate
- **Duration**: ~50 epochs
- **Output**: `models/gate/best_gate.pt`

### Stage 3: Joint Fine-tuning
- **Objective**: End-to-end optimization with all constraints
- **Method**: Unfreeze all components, joint training
- **Duration**: ~50 epochs
- **Output**: `models/joint/best_model.pt`

## ⚙️ Optimized Training Configuration

The system uses the following optimized hyperparameters for improved performance:

### Model Architecture
- **Hidden Dimension**: 512 (increased from 256)
- **Encoder Layers**: 10 (increased from 8)
- **Batch Size**: 64 (increased from 32)

### Training Parameters
- **Learning Rates**:
  - Pretraining: 5e-4 (reduced from 1e-3)
  - Expert Training: 5e-4 (reduced from 1e-3)
  - Gate Training: 5e-4 (reduced from 1e-3)
  - Joint Training: 5e-5 (reduced from 1e-4)
- **Weight Decay**: 1e-5 (added for regularization)
- **Early Stopping**: Patience of 10-15 epochs

### Performance Improvements
- Larger model capacity for better representation learning
- Lower learning rates for more stable training
- Regularization to prevent overfitting
- Extended training for better convergence

## 📈 Key Features

### 1. **Missingness-Aware Architecture**
- Handles missing values as latent variables (no zero-filling)
- MAS-Gate routes based on missing patterns
- Separate embeddings for values and missingness

### 2. **Physics-Calibrated Constraints**
- Differentiable constraint projection
- Mass balance enforcement
- Chemical domain knowledge integration

### 3. **Expert Specialization**
- Each expert specializes in specific output types
- Automatic column mapping and routing
- Handles variable output dimensions

### 4. **Comprehensive Training Pipeline**
- Four-stage progressive training
- Early stopping and checkpointing
- Automatic hyperparameter management

## 📊 Monitoring and Analysis

The system generates comprehensive training analytics:

- **Training curves**: MSE loss, mass balance error, soft penalties
- **Routing analysis**: Expert usage distribution, routing entropy
- **Constraint satisfaction**: Hard and soft constraint violations
- **Model checkpoints**: Best models saved at each stage

## 🔬 For Research

This implementation supports the research claims:

1. **Adequate Dataset Coverage**: Statistical analysis of operating space
2. **Traditional vs. Expert Filling**: Comparison with KNN, zero-filling
3. **MoE for Missing Values**: Novel approach inspired by LLM MoE
4. **Real-world Validation**: Framework for lab verification

### Generated Figures for Papers
- Training curves (log MSE + Mass-Balance Error)
- Gate routing heatmaps (sample → expert assignments)
- Ablation study results (baseline vs. Stage 3)
- Constraint satisfaction analysis

## 🛠️ Development

### Code Standards
- Python 3.11
- Black formatting (line length 88)
- Type hints with mypy
- NumPy-style docstrings
- Unit tests with pytest

### Adding New Constraints
1. Implement in `src/rules/hard.py` or `src/rules/soft.py`
2. Update projection layer in `src/model/projection.py`
3. Modify loss computation in `src/model/chem_moe.py`

### Extending to New Datasets
1. Add data loading logic in `src/io/dataset.py`
2. Update column mappings and expert indices
3. Adjust model architecture if needed

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{pc_mg_moe_2024,
  title={Physics-Calibrated, Missingness-Gated Mixture-of-Experts for Polymer Pyrolysis Yield Prediction},
  author={[Your Name]},
  journal={[Journal Name]},
  year={2024}
}
```

## 📄 License

[Add your license information here]

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes following the code standards
4. Add tests for new functionality
5. Submit a pull request

## 📞 Support

For questions or issues:
- Open a GitHub issue
- Check the documentation in `data/README.md`
- Review the training logs in `models/*/training.log`
