import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# Load Clean Dataset
# ==========================================

df = pd.read_csv("data/cleaned_games.csv")

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Summary:")
print(df.describe())

# ==========================================
# 1. White Rating Distribution
# ==========================================

plt.figure(figsize=(8,5))
plt.hist(df["white_rating"], bins=30)
plt.title("White Player Rating Distribution")
plt.xlabel("White Rating")
plt.ylabel("Frequency")
plt.show()

# ==========================================
# 2. Black Rating Distribution
# ==========================================

plt.figure(figsize=(8,5))
plt.hist(df["black_rating"], bins=30)
plt.title("Black Player Rating Distribution")
plt.xlabel("Black Rating")
plt.ylabel("Frequency")
plt.show()

# ==========================================
# 3. Winner Distribution
# ==========================================

winner_counts = df["winner"].value_counts()

plt.figure(figsize=(6,4))
plt.bar(winner_counts.index, winner_counts.values)
plt.title("Winner Distribution")
plt.xlabel("Winner")
plt.ylabel("Number of Games")
plt.show()

# ==========================================
# 4. Victory Status Distribution
# ==========================================

victory_counts = df["victory_status"].value_counts()

plt.figure(figsize=(6,4))
plt.bar(victory_counts.index, victory_counts.values)
plt.title("Victory Status Distribution")
plt.xlabel("Victory Status")
plt.ylabel("Number of Games")
plt.xticks(rotation=20)
plt.show()

# ==========================================
# 5. Turns Distribution
# ==========================================

plt.figure(figsize=(8,5))
plt.hist(df["turns"], bins=30)
plt.title("Distribution of Number of Turns")
plt.xlabel("Turns")
plt.ylabel("Frequency")
plt.show()

print("\nEDA Completed Successfully!")