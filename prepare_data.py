import pandas as pd

# Load raw dataset
df = pd.read_csv("data/twitter_training.csv", header=None)

# Assign column names
df.columns = ["id", "entity", "sentiment", "tweet"]

# Keep only required columns
df = df[["tweet", "sentiment"]]

# Convert sentiment labels to lowercase
df["sentiment"] = df["sentiment"].str.lower()

# Save cleaned dataset
df.to_csv("data/twitter_training_clean.csv", index=False)

print("Dataset prepared successfully!")
