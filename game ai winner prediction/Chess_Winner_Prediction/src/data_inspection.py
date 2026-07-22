import pandas as pd

# ==========================================
# Load Dataset
# ==========================================
df = pd.read_csv("data/games.csv")

print("=" * 60)
print("CHESS DATASET INSPECTION")
print("=" * 60)

# Dataset Shape
print("\n1. Dataset Shape")
print(df.shape)

# Column Names
print("\n2. Column Names")
print(df.columns.tolist())

# Data Types
print("\n3. Data Types")
print(df.dtypes)

# Missing Values
print("\n4. Missing Values")
print(df.isnull().sum())

# Duplicate Rows
print("\n5. Duplicate Rows")
print(df.duplicated().sum())

# Memory Usage
print("\n6. Memory Usage")
print(df.memory_usage(deep=True))

# Unique Values
print("\n7. Unique Values")
print(df.nunique())

print("\nInspection Completed Successfully!")