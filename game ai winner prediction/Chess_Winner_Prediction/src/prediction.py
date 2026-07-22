import joblib
import pandas as pd

# ==========================================
# Load Model
# ==========================================

model = joblib.load("models/chess_xgboost_model.pkl")

# ==========================================
# Load Encoders
# ==========================================

winner_encoder = joblib.load("models/winner_encoder.pkl")
victory_encoder = joblib.load("models/victory_encoder.pkl")
increment_encoder = joblib.load("models/increment_encoder.pkl")
eco_encoder = joblib.load("models/eco_encoder.pkl")
opening_encoder = joblib.load("models/opening_encoder.pkl")

# ==========================================
# Sample Input
# ==========================================

sample = pd.DataFrame({
    "rated": [True],
    "turns": [45],
    "victory_status": [victory_encoder.transform(["mate"])[0]],
    "increment_code": [increment_encoder.transform(["10+0"])[0]],
    "white_rating": [1600],
    "black_rating": [1500],
    "opening_eco": [eco_encoder.transform(["C20"])[0]],
    "opening_name": [
        opening_encoder.transform(
            ["King's Pawn Game: Leonardis Variation"]
        )[0]
    ],
    "opening_ply": [3]
})

# ==========================================
# Prediction
# ==========================================

prediction = model.predict(sample)

winner = winner_encoder.inverse_transform(prediction)

print("=" * 50)
print("PREDICTION")
print("=" * 50)
print("Predicted Winner:", winner[0])

# ==========================================
# Prediction Probability
# ==========================================

prob = model.predict_proba(sample)

print("\nPrediction Probabilities:")

for cls, p in zip(winner_encoder.classes_, prob[0]):
    print(f"{cls}: {p:.4f}")