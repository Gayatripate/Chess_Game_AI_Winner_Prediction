import pandas as pd

print("Program Started")

df = pd.read_csv("data/games.csv")

print("Dataset Loaded Successfully!")

print(df.head())

print(df.shape)

print(df.columns)

print(df.info())