import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================
# Load Encoded Dataset
# ==========================================

df = pd.read_csv("data/encoded_games.csv")

print("=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

# ==========================================
# Features and Target
# ==========================================

X = df.drop("winner", axis=1)

y = df["winner"]

print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)

print("\nTraining Labels")
print(y_train.shape)

print("\nTesting Labels")
print(y_test.shape)

print("\nTrain-Test Split Completed Successfully!")