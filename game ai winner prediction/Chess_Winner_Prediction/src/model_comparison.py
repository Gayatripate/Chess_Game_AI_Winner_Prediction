import pandas as pd

results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        0.6696,
        0.6067,
        0.6938,
        0.8777
    ]
}

df = pd.DataFrame(results)

print("=" * 50)
print("MODEL COMPARISON")
print("=" * 50)
print(df)

best = df.loc[df["Accuracy"].idxmax()]

print("\nBest Model")
print(best)