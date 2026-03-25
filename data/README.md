# Data Analysis Outputs

This directory contains the raw data and analysis outputs for the Chem-MoE project.

## Directory Structure

```
data/
├── raw/                    # Raw data files
│   ├── all.xlsx           # Main dataset
│   ├── sub1.xlsx          # Subset 1
│   ├── sub2.xlsx          # Subset 2
│   ├── sub3.xlsx          # Subset 3
│   └── sub4.xlsx          # Subset 4
└── README.md              # This file
```

## Analysis Outputs

The exploratory data analysis (EDA) generates several outputs:

1. **Statistical Reports**
   - Missing value analysis (`report_missing`)
   - Numerical statistics (`describe_numericals`)
   - Learning curves for model performance analysis

2. **Visualizations** (saved in `fig/` directory)
   - Temperature distribution plots
   - Yield distribution boxplots
   - Missingness patterns
   - Feature embeddings (UMAP/PCA)
   - Learning curves

3. **PDF Report** (saved in `reports/` directory)
   - Comprehensive EDA report (`all_profile.pdf`)

## How to Use

1. **View Raw Data**
   - Open `all.xlsx` to view the complete dataset
   - Subsets 1-4 contain different partitions of the data

2. **Run Analysis**
   - Execute `notebooks/01_data_eda.ipynb` to regenerate all analyses
   - The notebook will create all visualizations and reports

3. **Interpret Results**
   - Check `reports/all_profile.pdf` for a complete analysis
   - Individual plots are available in the `fig/` directory
   - Statistical summaries are generated in the notebook

## Data Description

The dataset contains chemical reaction data with the following key features:
- Temperature measurements
- Yield values for different reactions
- Various chemical properties and conditions

For detailed analysis and insights, please refer to the generated reports and visualizations. 