import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# Load Model
# ==========================================

model = joblib.load("models/chess_xgboost_model.pkl")

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/encoded_games.csv")

X = df.drop("winner", axis=1)

# ==========================================
# Feature Importance
# ==========================================

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)
print(feature_importance)

# ==========================================
# Plot
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Feature Importance - XGBoost")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.show()