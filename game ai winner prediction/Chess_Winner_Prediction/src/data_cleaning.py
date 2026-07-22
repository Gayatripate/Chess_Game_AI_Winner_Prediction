import pandas as pd

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/games.csv")

print("=" * 60)
print("DATA CLEANING")
print("=" * 60)

# ------------------------------------------
# Original Shape
# ------------------------------------------

print("\nOriginal Shape:")
print(df.shape)

# ------------------------------------------
# Remove Duplicate Rows
# ------------------------------------------

df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)

# ------------------------------------------
# Remove Unnecessary Columns
# ------------------------------------------

columns_to_drop = [
    "id",
    "created_at",
    "last_move_at",
    "white_id",
    "black_id",
    "moves"
]

df.drop(columns=columns_to_drop, inplace=True)

print("\nColumns After Dropping:")
print(df.columns)

print("\nFinal Shape:")
print(df.shape)

# ------------------------------------------
# Save Clean Dataset
# ------------------------------------------

df.to_csv("data/cleaned_games.csv", index=False)

print("\nClean Dataset Saved Successfully!")