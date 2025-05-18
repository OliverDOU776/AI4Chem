### README.md

---

# **Mixture of Expert System for Multi-Model Regression and Prediction**

This repository implements a **Mixture of Expert (MoE) system** where multiple models are trained on different sub-datasets, and their predictions are aggregated to form a final prediction. It also provides a script to train a single model on the full dataset. The project is built using Python and includes various models such as Neural Networks, Kolmogorov-Arnold Networks (KAN), XGBoost, and Random Forest. The aim is to compare the performance of these models and evaluate whether the MoE system performs better than training a single model on the full dataset.

## Project Structure

```
.
├── data/                   # Data directory
│   ├── raw/               # Raw data files
│   └── README.md          # Data documentation
├── src/                   # Source code
│   ├── data/             # Data processing modules
│   ├── plots/            # Visualization modules
│   └── experiments/      # Model training and evaluation
├── notebooks/            # Jupyter notebooks
├── tests/               # Unit tests
├── fig/                # Generated figures
└── reports/            # Analysis reports
```

## Exploratory Data Analysis (EDA)

The project includes a comprehensive EDA suite for analyzing the chemical reaction dataset:

### Key Features

1. **Statistical Analysis**
   - Missing value analysis
   - Numerical statistics with custom percentiles
   - Learning curve analysis

2. **Visualizations**
   - Temperature distribution plots
   - Yield distribution boxplots
   - Missingness patterns
   - Feature embeddings (UMAP/PCA)
   - Learning curves

3. **Documentation**
   - Jupyter notebook with step-by-step analysis
   - PDF report generation
   - Data documentation

### How to Run EDA

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the EDA notebook:
   ```bash
   jupyter notebook notebooks/01_data_eda.ipynb
   ```

3. View the generated report:
   ```bash
   open reports/all_profile.pdf
   ```

## Development

- Python 3.11
- Code formatting: black (line length 88)
- Type hints required
- Unit tests with pytest

## License

[Add your license information here]
