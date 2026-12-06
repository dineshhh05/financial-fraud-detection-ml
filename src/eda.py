import pandas as pd

# Load the dataset
df = pd.read_csv("data/paysim_dataset.csv", nrows=1_048_575)

print ("\n\n#============ ED ANALYSIS ============#\n")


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

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nTransaction types:")
print(df["type"].value_counts())

print("\nTransaction types (%):")
print(df["type"].value_counts(normalize=True) * 100)

numeric_columns = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

print("\nNegative numerical values:")
print((df[numeric_columns] < 0).sum())

print("\nDescriptive statistics:")
print(df.describe().T)

print("\nUnique fraud labels:")
print(df["isFraud"].unique())

print("\nUnique flagged fraud labels:")
print(df["isFlaggedFraud"].unique())

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

#Excel's limit verification
# print("\nFirst 1,048,575 records:")
# print(df.head(1048575)["isFraud"].value_counts())