import pandas as pd

# Load the data
df = pd.read_excel('data/raw/all.xlsx', engine='openpyxl')

print('Columns:', df.columns.tolist())
print('\nData types:')
print(df.dtypes)
print('\nSample data:')
print(df.head())

print('\nUnique values in each column:')
for col in df.columns:
    unique_vals = df[col].unique()[:10]
    print(f'{col}: {unique_vals}')

print(f'\nDataFrame shape: {df.shape}')
