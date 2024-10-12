### README.md

---

# **Mixture of Expert System for Multi-Model Regression and Prediction**

This repository implements a **Mixture of Expert (MoE) system** where multiple models are trained on different sub-datasets, and their predictions are aggregated to form a final prediction. It also provides a script to train a single model on the full dataset. The project is built using Python and includes various models such as Neural Networks, Kolmogorov-Arnold Networks (KAN), XGBoost, and Random Forest. The aim is to compare the performance of these models and evaluate whether the MoE system performs better than training a single model on the full dataset.

---

## **Folder Structure**

```bash
project_root/
│
├── data/                # Datasets directory
│   ├── all.xlsx         # Full dataset with NaNs
│   ├── sub1.xlsx        # Sub-dataset 1
│   ├── sub2.xlsx        # Sub-dataset 2
│   ├── sub3.xlsx        # Sub-dataset 3
│   ├── sub4.xlsx        # Sub-dataset 4
│
├── models/              # Model definitions
│   ├── NN_model.py      # Neural Network implementation
│   ├── KAN_model.py     # Kolmogorov-Arnold Network (KAN) implementation
│   ├── XGBoost_model.py # XGBoost model implementation
│   ├── RandomForest.py  # Random Forest model implementation
│
├── train/               # Training scripts
│   ├── train_moe.py     # Script for training the Mixture of Experts
│   ├── train_single.py  # Script for training on the full dataset
│
├── evaluation/          # Evaluation and analysis scripts
│   ├── evaluate.py      # Performance evaluation (MSE, MAE, etc.)
│   ├── correlation.py   # Correlation matrix and feature importance analysis
│
├── utils/               # Utility functions
│   ├── preprocess.py    # Handling missing values and data cleaning
│   ├── aggregation.py   # Aggregation functions for MoE (averaging, stacking)
│
├── main.py              # Main script to combine everything and run
└── README.md            # Project documentation
```

---

## **Requirements**

To install the required packages, use the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

If you are using **PyKAN** for Kolmogorov-Arnold Networks, follow the [PyKAN installation guide](https://github.com/KindXiaoming/pykan) or run:

```bash
pip install pykan
```

---

## **How to Run the Project**

1. **Preprocess the data**:
   - Clean the data by handling missing values using the `preprocess.py` script.
   
   Example:
   ```bash
   python utils/preprocess.py
   ```

2. **Train individual models**:
   - Train separate models on each of the sub-datasets using `train_moe.py` or train a model on the full dataset with `train_single.py`.

   Example (training mixture of experts):
   ```bash
   python train/train_moe.py
   ```

   Example (training single model):
   ```bash
   python train/train_single.py
   ```

3. **Evaluate models**:
   - Use the `evaluate.py` script to compare the performance (MSE, MAE, etc.) of the models and visualize training loss or feature importance.

   Example:
   ```bash
   python evaluation/evaluate.py
   ```

4. **Run the final prediction**:
   - Run the `main.py` script to integrate the predictions from the trained models and generate final outputs using the MoE aggregation strategy.

   Example:
   ```bash
   python main.py
   ```

---

## **Aggregation Algorithms for Mixture of Experts**

- **Simple Averaging**: Averages predictions from all models.
- **Weighted Averaging**: Assigns a weight to each model based on its validation performance.
- **Stacking**: Combines the predictions through a meta-learner such as a regression model.

---

## **Models Implemented**

- **Neural Networks (NN)**: Simple MLP architecture for general-purpose regression.
- **Kolmogorov-Arnold Networks (KAN)**: A more mathematically interpretable model that utilizes edge-based activation functions.
- **XGBoost**: Efficient gradient boosting decision trees, optimized for structured data.
- **Random Forest**: A robust ensemble model that prevents overfitting.

---

## **Evaluation and Analysis**

- **Metrics**: MSE, MAE, and R² score for evaluating model performance.
- **Correlation Analysis**: Provides a correlation matrix between input and output fields to gain insights into feature relationships.
- **Feature Importance**: For tree-based models, feature importance scores are calculated to explain model predictions.

---

## **Contributions**

Feel free to submit issues or pull requests for improvements or bug fixes!

---

## **License**

This project is licensed under the MIT License. See the LICENSE file for details.

---

## **References**

- [PyKAN Repository](https://github.com/KindXiaoming/pykan)
