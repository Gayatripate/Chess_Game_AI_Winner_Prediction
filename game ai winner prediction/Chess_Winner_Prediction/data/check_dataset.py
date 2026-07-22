import pandas as pd
import os

path = "games.csv"

if os.path.exists(path):
    print("✅ Dataset file found")

    df = pd.read_csv(path)

    print("✅ Dataset loaded successfully")
    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

else:
    print("❌ Dataset not found")