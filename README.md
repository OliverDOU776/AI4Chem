# AI4Chem: Neural Network and KAN Model Comparison

This repository contains Python code for building and comparing two models — **Kolmogorov–Arnold Networks (KAN)** and **Neural Networks (NN)** — in the context of hydrocarbon prediction based on input chemical features. The **Neural Networks (NN)** are trained and compared in two variations: with and without domain-specific constraints in the loss function.

Additionally, a **KAN Model** is provided, which offers an alternative architecture for the same task. The models are evaluated using **Mean Absolute Error (MAE)** and visualized through training and testing accuracy plots.

## Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Model Descriptions](#model-descriptions)
  - [Neural Networks (NN) - With and Without Constraints](#neural-networks-nn---with-and-without-constraints)
  - [Kolmogorov–Arnold Networks (KAN)](#kolmogorovarnold-networks-kan)
- [TODO](#todo)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Overview

The main goals of this repository are to:

The repository contains:
1. A **Simple Neural Network** implemented in PyTorch to predict hydrocarbon outputs based on input features such as `PP`, `PS`, `PVC`, etc.
   - The model is trained in two variations:
     1. **With Constraints**: Includes domain-specific constraints in the loss function to improve model generalization.
     2. **Without Constraints**: A standard MSE loss function is used for comparison.
2. A **KAN Model** implemented with a different architecture for the same task, offering a different perspective on model performance.

The models are evaluated using **Mean Absolute Error (MAE)** as the accuracy metric, and the results are visualized through training and testing accuracy plots.

## Repository Structure

```bash
AI4Chem/
│
├── data/                 # Dataset files (place your .xlsx files here)
│
├── model_ckpt/           # Model checkpoints (for saving trained models)
│
├── results/              # Generated results (plots, logs, etc.)
│
├── video_img/            # Video and image files related to results or visualizations
│
├── KAN.py                # Kolmogorov–Arnold Networks model implementation
├── NN.py                 # Neural Network model implementation (with and without constraints)
└── README.md             # Repository documentation
```

## Requirements

To run the code in this repository, the following libraries are required:

- Python 3.7+
- PyTorch
- Matplotlib
- scikit-learn
- Pandas
- Numpy

You can install these dependencies using the following command:

```bash
pip install torch matplotlib scikit-learn pandas numpy
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/OliverDOU776/AI4Chem.git
   cd AI4Chem
   ```

2. Prepare the dataset:
   - Place your dataset file (`useful_data.xlsx`) in the `data/` directory.

3. Run the **Neural Network (NN)** code (with and without constraints):
   ```bash
   python NN.py
   ```

4. Run the **Kolmogorov–Arnold Networks (KAN)** code (with and without constraints):
   ```bash
   python KAN.py
   ```

After running the models, a plot comparing the training and testing accuracies (MAE) will be saved in the `results/` folder, and the final test MAE for each model will be printed in the console.

## Model Descriptions

### Neural Networks (NN) - With and Without Constraints

The **Neural Network (NN)** model is implemented using PyTorch and consists of three fully connected layers:
- Input layer: Takes in the chemical feature inputs.
- Hidden layers: Two hidden layers with ReLU activation functions.
- Output layer: Predicts nine different hydrocarbon outputs.

**With Constraints**:
- A custom loss function is defined that incorporates domain-specific constraints:
  - High `PS` should correspond to high `Styrene` and `Aromatics`.
  - `PVC` should correlate with `Cl (Chlorine)`.

**Without Constraints**:
- A standard MSE loss is used without incorporating any domain-specific constraints.

### Kolmogorov–Arnold Networks (KAN)

The **Kolmogorov–Arnold Networks (KAN)** model uses an advanced architecture designed to approximate multivariate functions in a more efficient way. This model is trained on the same task, predicting hydrocarbon outputs based on chemical feature inputs.

KAN.py contains the implementation of the model and the comparison results are saved in the `results/` folder.

## TODO

- [x] Completed the code for Kolmogorov–Arnold Networks (KAN) and Neural Networks (NN)
- [x] Added constraints in the NN loss function and compared results with and without constraints
- [ ] Improve the evaluation metric to better capture the model performance
- [ ] Improve the way of handling missing data (filling NA values)
- [ ] Implement advanced feature engineering by encoding categorical values in the input dataset

## Results

The results of training and testing are saved in the `results/` folder. This includes accuracy comparison plots (`comparison.png`) and other relevant metrics.

The comparison of **MAE** for the models (with and without constraints) should show how constraints impact the model's generalization ability.

## Contributing

If you would like to contribute to this repository, feel free to submit a pull request or raise an issue.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.