import pandas as pd

# Load the dataset
df = pd.read_csv("data/paysim_dataset.csv")

# Display the first five records
print("\nFirst five records:")
print(df.head())

# Dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

# Column names
print("\nColumn names:")
print(df.columns.tolist())

# Data types and dataset information
print("\nDataset information:")
df.info()

# Target variable distribution
print("\nFraud distribution:")
print(df["isFraud"].value_counts())

# Target variable distribution in percentages
print("\nFraud distribution (%):")
print(df["isFraud"].value_counts(normalize=True) * 100)