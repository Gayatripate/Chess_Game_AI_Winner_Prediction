import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder

# ==========================================
# Load Clean Dataset
# ==========================================

df = pd.read_csv("data/cleaned_games.csv")

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# ==========================================
# Create Label Encoders
# ==========================================

winner_encoder = LabelEncoder()
victory_encoder = LabelEncoder()
increment_encoder = LabelEncoder()
eco_encoder = LabelEncoder()
opening_encoder = LabelEncoder()

# ==========================================
# Encode Target
# ==========================================

df["winner"] = winner_encoder.fit_transform(df["winner"])

# ==========================================
# Encode Features
# ==========================================

df["victory_status"] = victory_encoder.fit_transform(df["victory_status"])

df["increment_code"] = increment_encoder.fit_transform(df["increment_code"])

df["opening_eco"] = eco_encoder.fit_transform(df["opening_eco"])

df["opening_name"] = opening_encoder.fit_transform(df["opening_name"])

# ==========================================
# Save Encoders
# ==========================================

joblib.dump(winner_encoder, "models/winner_encoder.pkl")
joblib.dump(victory_encoder, "models/victory_encoder.pkl")
joblib.dump(increment_encoder, "models/increment_encoder.pkl")
joblib.dump(eco_encoder, "models/eco_encoder.pkl")
joblib.dump(opening_encoder, "models/opening_encoder.pkl")

# ==========================================
# Save Encoded Dataset
# ==========================================

df.to_csv("data/encoded_games.csv", index=False)

print("\nEncoded Dataset Saved Successfully!")

print("\nFirst Five Rows")

print(df.head())

print("\nDataset Shape")

print(df.shape)