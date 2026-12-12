
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train.csv"

df = pd.read_csv(TRAIN_PATH)

df["category"] = df["category"].astype(str).str.strip().str.upper()
df["intent"] = df["intent"].astype(str).str.strip()

print("\n========== RIZZOLVE INTENT INSPECTION ==========\n")

# Show how many examples each intent has within each category.
mapping = (
    df.groupby(["category", "intent"])
    .size()
    .reset_index(name="records")
    .sort_values(["category", "intent"])
)

print("--- CATEGORY / INTENT MAPPING ---")
print(mapping.to_string(index=False))

# Check whether an intent appears under multiple categories.
print("\n--- INTENTS MAPPED TO MULTIPLE CATEGORIES ---")

category_counts = df.groupby("intent")["category"].nunique()
multi_category = category_counts[category_counts > 1]

if multi_category.empty:
    print("None. Every intent belongs to exactly one category.")
else:
    for intent in multi_category.index:
        categories = sorted(
            df.loc[df["intent"] == intent, "category"].unique()
        )
        print(f"{intent}: {categories}")

# Show representative messages for every intent.
print("\n--- SAMPLE MESSAGE PER INTENT ---")

for intent in sorted(df["intent"].unique()):
    sample = df.loc[df["intent"] == intent].iloc[0]

    print(
        f"\nIntent: {intent}"
        f"\nCategory: {sample['category']}"
        f"\nMessage: {sample['cleaned_text']}"
    )

print("\n========== INSPECTION COMPLETED ==========\n")
