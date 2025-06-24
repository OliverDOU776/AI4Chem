# PC-MG-MoE: Polymer Constrained Multi-Gate Mixture of Experts

A sophisticated AI system for polymer pyrolysis prediction using Physics-Calibrated, Missingness-Gated Mixture of Experts.

## 🎯 Project Overview

This repository implements a novel machine learning approach for predicting polymer pyrolysis product yields, combining:
- **Multi-Gate Mixture of Experts (MoE)** for specialized prediction heads
- **Physics-based constraints** ensuring chemical feasibility  
- **Missingness-aware gating** handling incomplete data
- **Advanced chemistry rules** preserving elemental balance and reaction specificity

## 🌐 Web Demo Features

![alt text](fig/image.png)

**Main Prediction Interface (`/`):**
- **Real PC-MG-MoE Model**: Uses the actual trained neural network model
- **Detailed Product Analysis**: Predicts 9 different output products:
  - Primary phases: Gas, Liquid, Solid
  - Hydrocarbon fractions: Gasoline (C5-C12), Diesel (C13-C20), Wax (>C21)
  - Specialty products: Aromatics, BTX, Styrene
- **Interactive Input Forms**: 5 polymer types (PE, PP, PS, PVC, OTHER) with real-time validation
- **Expert Routing Visualization**: Shows which expert network handled the prediction
- **Chemistry Validation**: Real-time mass balance checking and constraint verification

![alt text](fig/image-1.png)

**Parameter Optimizer (`/optimize`):**
- **Lab-Configurable Constraints**: Customize parameter ranges based on your equipment
- **Monte Carlo Optimization**: Intelligent sampling within lab constraints
- **Multi-Product Targeting**: Optimize for Gas, Liquid, Solid, or detailed products
- **Top 5 Results**: Ranked optimal conditions with complete process details

## 🚀 Quick Start

### 1. Environment Setup

**Create and activate virtual environment:**

**Linux/macOS:**
```bash
# Create virtual environment
python -m venv ai4chem_env

# Activate virtual environment
source ai4chem_env/bin/activate
```

**Windows:**
```powershell
# Create virtual environment
python -m venv ai4chem_env

# Activate virtual environment
ai4chem_env\Scripts\Activate.ps1
# Or for Command Prompt: ai4chem_env\Scripts\activate.bat
```

### 2. Installation

```bash
# Clone repository
git clone <repository-url>
cd AI4Chem

# Install dependencies
pip install -r requirements.txt
```

### 3. Dataset Analysis

Explore and analyze the polymer pyrolysis dataset using our interactive Jupyter notebook:

```bash
# Start Jupyter notebook server
jupyter notebook

# Open the data exploration notebook
# Navigate to: notebooks/01_data_eda.ipynb
```

The notebook `01_data_eda.ipynb` provides comprehensive analysis of:
- Dataset structure and composition
- Polymer feedstock distributions
- Temperature and catalyst effects
- Product yield patterns and correlations
- Missing data analysis
- Statistical summaries and visualizations

### 4. Web Demo

This project includes a web-based demonstration interface for real-time predictions and parameter optimization.

```bash
python demo_ui.py
```

Visit `http://localhost:5000` for the main prediction interface or `http://localhost:5000/optimize` for parameter optimization.

## 📋 Prerequisites

- **Python**: 3.11+ recommended
- **Operating System**: Windows 10+, Linux (Ubuntu 18.04+), or macOS 10.15+
- **Memory**: 4GB RAM minimum, 8GB recommended
- **Storage**: 2GB free space for models and data


## 🧪 Model Architecture

### Core Components
- **Masked Shared Encoder**: 10-layer MLP handling missing values through learned embeddings
- **4 Expert Networks**: Specialized for different polymer types and conditions  
- **MAS-Gate**: Missingness-Aware Soft gating mechanism for expert routing
- **Chemical Constraints**: Physics-based projection ensuring realistic outputs

### Model Performance
- **Expert Specialization**: Each expert focuses on specific polymer types
- **Chemical Accuracy**: Built-in constraints ensure mass balance and reaction feasibility
- **Robust Predictions**: Handles missing data through learned representations

## 📊 Dataset

- **Full Dataset** (`data/raw/all.xlsx`): 150+ samples covering diverse operating conditions
- **Sub-datasets** (`data/raw/sub1-4.xlsx`): Expert-specific training data splits
- **Input Features**: PE, PP, PS, PVC, OTHER compositions + temperature + catalyst
- **Output Products**: 9 detailed pyrolysis products with chemical constraints

## 🔬 Chemistry Rules & Constraints

### Hard Constraints
- **Mass Balance**: All yields sum ≤ 1.0
- **Non-negativity**: No negative product yields
- **Elemental Balance**: Carbon, Hydrogen, Oxygen, Chlorine conservation

### Chemical Specificity
- **PVC Constraints**: No styrene production from PVC feedstock
- **PS Preferences**: Polystyrene favors aromatic and styrene products
- **Temperature Effects**: Higher temperatures increase gas yields

## 🎯 Usage Examples

### Basic Prediction
```python
from demo_ui import predict_with_model

# Polymer composition: [PE, PP, PS, PVC, OTHER]
compositions = [0.4, 0.3, 0.2, 0.1, 0.0]
temperature = 450  # °C
catalyst = 1       # With catalyst

predictions, expert, weights = predict_with_model(compositions, temperature, catalyst)
print("Product yields:", predictions)
print("Expert assignment:", expert)
```

### Lab-Specific Optimization
```python
from demo_ui import optimize_parameters

# Configure for your lab's equipment
results = optimize_parameters(
    target_product='Liquid',
    n_samples=1000,
    temp_range=(400, 600),          # Your reactor range
    catalyst_options=[1],           # Catalytic only
    composition_constraints={        # Your feedstock limits
        'PE': (0.2, 0.8),
        'PS': (0.0, 0.3)
    }
)

print("Optimal conditions:", results[0])
```

## 🏗️ Project Structure

```
AI4Chem/
├── src/                    # Source code
│   ├── model/             # Neural network models
│   ├── data_io/           # Data loading and processing
│   ├── rules/             # Chemistry constraints
│   └── utils.py           # Utilities
├── models/                # Trained model checkpoints
│   ├── joint/            # Final PC-MG-MoE model
│   ├── experts/          # Individual expert models
│   ├── gate/             # Gating network
│   └── pretrain/         # Pretrained encoder
├── data/                  # Datasets
│   └── raw/              # Excel data files
├── tests/                 # Unit tests
├── notebooks/            # Jupyter notebooks
├── demo_ui.py            # Web demonstration
└── requirements.txt      # Dependencies
```

## 🔧 Development

### Training New Models
```bash
# Complete pipeline
python src/train_all.py

# Individual stages
python src/train_pretrain.py    # Stage 1: Encoder pretraining
python src/train_expert.py      # Stage 2: Expert training  
python src/train_gate.py        # Stage 3: Gate training
python src/train_joint.py       # Stage 4: Joint fine-tuning
```

### Testing
```bash
# Run test suite
python -m pytest tests/

# Demo functionality
python -c "from demo_ui import predict_with_model; print(predict_with_model([0.4,0.3,0.2,0.1,0], 450, 1))"
```

## 📈 Technical Features

### Advanced ML Techniques
- **Mixture of Experts**: Specialized networks for different operating regimes
- **Attention Mechanisms**: Missingness-aware gating for optimal expert selection
- **Physics Integration**: Chemical constraints as differentiable layers
- **Multi-Task Learning**: Joint optimization of multiple product streams

### Real-World Applications
- **Process Optimization**: Find optimal conditions for desired products
- **Equipment Planning**: Understand temperature and catalyst requirements
- **Feedstock Analysis**: Predict yields from different polymer mixtures
- **Research Support**: Validate experimental designs computationally

## 🌟 Key Innovations

1. **Physics-Calibrated Predictions**: Chemical constraints ensure realistic outputs
2. **Missingness-Aware Gating**: Robust handling of incomplete process data
3. **Expert Specialization**: Different networks for different polymer types
4. **Lab-Configurable Demo**: Customizable for different laboratory capabilities
5. **Comprehensive Output**: 9 detailed product predictions beyond simple Gas/Liquid/Solid

## 📋 Cross-Platform Compatibility

- **Windows**: Tested on Windows 10/11 with PowerShell
- **Linux/macOS**: Compatible with standard Python environments
- **Web Interface**: Responsive design works on desktop and mobile
- **Model Deployment**: PyTorch models portable across platforms

---

**⚠️ Research Disclaimer**: This is a research prototype. Validate all predictions experimentally before industrial application. The model provides guidance but cannot replace proper experimental validation and safety protocols. 