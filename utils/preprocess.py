import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler

# Load dataset
def load_data(file_path):
    return pd.read_csv(file_path)

# Handle missing values
def handle_missing_values(df, strategy='mean', knn=False, k=5):
    if knn:
        # KNN imputation for missing values
        imputer = KNNImputer(n_neighbors=k)
        df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    else:
        # Simple imputation (mean, median, or constant)
        imputer = SimpleImputer(strategy=strategy)
        df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    return df_imputed

# Normalize or scale the data (optional)
def scale_data(df, method='standard'):
    if method == 'standard':
        # Standardize the data (zero mean, unit variance)
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
    else:
        # Normalize to range [0,1]
        df_scaled = (df - df.min()) / (df.max() - df.min())
    
    return df_scaled

# Save cleaned data to CSV
def save_cleaned_data(df, output_file):
    df.to_csv(output_file, index=False)

def main():
    # Load the dataset
    input_file = 'data/train.csv'
    output_file = 'data/cleaned_train.csv'
    
    print(f"Loading data from {input_file}...")
    df = load_data(input_file)
    
    # Handle missing values (choose your strategy or KNN)
    print("Handling missing values...")
    df_cleaned = handle_missing_values(df, strategy='mean', knn=False)
    
    # (Optional) Scale or normalize the data
    print("Scaling the data...")
    df_scaled = scale_data(df_cleaned, method='standard')
    
    # Save the cleaned data
    print(f"Saving cleaned data to {output_file}...")
    save_cleaned_data(df_scaled, output_file)
    
    print("Data preprocessing completed!")

if __name__ == "__main__":
    main()
