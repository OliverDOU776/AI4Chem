# PC-MG-MoE: Physics-Constrained Mixture of Experts for Polymer Pyrolysis Prediction

A deep learning system for predicting polymer pyrolysis product yields using ensemble models with physics-based constraints and native missing value handling.

## Features

- **Ensemble Deep Learning**: 40 models trained with 5-fold CV for robust predictions
- **Native Missing Value Handling**: No imputation required - handles incomplete data directly
- **Multi-Output Prediction**: Predicts 9 pyrolysis products (Liquid, Gas, Solid, Gasoline, Diesel, Wax, Aromatics, BTX, Styrene)
- **Per-Dataset Specialization**: Separate models optimized for each subdataset
- **Web Demo**: Interactive web interface for predictions and parameter optimization

## Demo UI

### Prediction Interface
Enter polymer composition and process conditions to get yield predictions:

![Demo UI - Prediction](fig/image.png)

### Parameter Optimizer
Find optimal conditions for maximum product yield:

![Demo UI - Optimizer](fig/image-1.png)

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/AI4Chem.git
cd AI4Chem

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Latest Repo Layout

```text
AI4Chem/
├── baselines/                  # Baseline model comparisons
├── data/
│   └── raw/                   # Dataset files used by the public pipeline
├── models/                    # Downloaded checkpoints for figures and demo
│   ├── best_ensemble/
│   └── joint/
├── src/                       # Core source code
│   ├── model/
│   ├── data_io/
│   ├── plots/
│   └── rules/
├── demo_ui.py                 # Web demo application
├── train_best_model_v3.py     # Ensemble training script
└── generate_all_figures.py    # Figure generation script
```

### Download Released Checkpoints

Download the released model artifacts from Google Drive and place them under `models/` so the layout matches the structure above.

Google Drive: [Models](https://drive.google.com/drive/folders/1R72yLkkA0nbnZoMjEz54Soew8fKdY5Gz)

### Training

```bash
# Train the ensemble model
python train_best_model_v3.py
```

### Generate Figures

```bash
# Generate all publication figures
python generate_all_figures.py
```

### Web Demo

```bash
# Start web interface
python demo_ui.py
# Visit http://localhost:5000
```

## Dataset

- **Total Samples**: 1,455 pyrolysis experiments
- **4 Subdatasets**:
  - SUB1: 657 samples (Liquid, Gas, Solid)
  - SUB2: 203 samples (Liquid, Gasoline, Diesel, Wax)
  - SUB3: 404 samples (Liquid, Aromatics)
  - SUB4: 191 samples (Liquid, BTX, Styrene)

### Input Features (7)
| Feature | Description |
|---------|-------------|
| PE | Polyethylene (%) |
| PP | Polypropylene (%) |
| PS | Polystyrene (%) |
| PVC | Polyvinyl Chloride (%) |
| OTHER | Other polymers (%) |
| Temperature | Reaction Temperature (°C) |
| Catalyst | Catalyst presence (binary) |

### Output Variables (9)
Liquid, Gas, Solid, Gasoline (C5-C12), Diesel (C13-C20), Wax (>C21), Aromatics, BTX, Styrene

## Model Architecture

```text
PC-MG-MoE Ensemble:
├── Architecture: Deep MLP with Residual Blocks
├── Hidden Dimension: 384
├── Residual Blocks: 6
├── Activation: GELU
├── Dropout: 0.1
└── Training:
    ├── 5-fold Cross-Validation
    ├── 2 seeds per fold
    ├── Data Augmentation (noise injection, mixup)
    └── Total Models: 40 (10 per subdataset)
```

## Results

### Overall Comparison

| Metric | PC-MG-MoE (Ours) | Random Forest | Gradient Boosting | Improvement |
|--------|------------------|---------------|-------------------|-------------|
| **R²** | **0.655** | 0.335 | 0.335 | **+95%** |
| **MSE** | **199.3** | 236.7 | 239.0 | **-15.8%** |
| **MAE** | **9.72%** | 10.26% | 10.46% | **-5.3%** |

![Performance Comparison](figures/experiments/07_performance_comparison.png)

### Per-Subdataset Performance

| Subdataset | Samples | Outputs | R² | MAE |
|------------|---------|---------|-----|-----|
| SUB1 | 657 | Liquid, Gas, Solid | 0.630 | 10.76% |
| SUB2 | 203 | Liquid, Gasoline, Diesel, Wax | 0.525 | 11.15% |
| SUB3 | 404 | Liquid, Aromatics | 0.659 | 11.67% |
| SUB4 | 191 | Liquid, BTX, Styrene | 0.805 | 5.29% |

![Subdataset Performance](figures/experiments/04_subdataset_performance.png)

### Best Per-Output Results

| Output | R² | Pearson r |
|--------|-----|-----------|
| Styrene | 0.919 | 0.959 |
| BTX | 0.748 | 0.867 |
| Aromatics | 0.733 | 0.857 |
| Gas | 0.704 | 0.841 |

### Representative Figures

#### Prediction Scatter

![Prediction Scatter](figures/experiments/01_prediction_scatter.png)

#### Learning Curves

![Learning Curves](figures/experiments/05_learning_curves.png)

## Citation

If you use this code in your research, please cite:

```bibtex
@article{pc-mg-moe-2025,
  title={PC-MG-MoE: Physics-Constrained Mixture of Experts for Polymer Pyrolysis Prediction},
  author={Jingyang Bai, Zijia Wang, ...},
  journal={...},
  year={2026}
}
```

## License

MIT License
