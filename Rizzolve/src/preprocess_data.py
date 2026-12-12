
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.text_processing import clean_text

# ==========================================
# RIZZOLVE - DATA PREPROCESSING PIPELINE
# ==========================================

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = ROOT_DIR / "data" / "raw" / "customer_support_tickets.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\n========== RIZZOLVE DATA PREPROCESSING ==========")

df = pd.read_csv(RAW_PATH)

print(f"\nOriginal dataset size: {len(df)}")


# ==========================================
# 2. SELECT REQUIRED COLUMNS
# ==========================================

df = df[["instruction", "category", "intent"]].copy()

df.columns = ["text", "category", "intent"]


# ==========================================
# 3. HANDLE MISSING AND INVALID RECORDS
# ==========================================

df = df.dropna(subset=["text", "category"])

df["text"] = df["text"].astype(str)
df["category"] = df["category"].astype(str).str.strip().str.upper()
df["intent"] = df["intent"].fillna("unknown").astype(str).str.strip()

# Remove empty messages and labels
df = df[
    (df["text"].str.strip() != "") &
    (df["category"].str.strip() != "")
].copy()


# ==========================================
# 4. TEXT CLEANING (shared module)
# ==========================================

df["cleaned_text"] = df["text"].apply(clean_text)


# ==========================================
# 5. REMOVE EMPTY CLEANED MESSAGES
# ==========================================

df = df[df["cleaned_text"] != ""].copy()


# ==========================================
# 6. HANDLE CONFLICTING LABELS
# ==========================================

# Identify messages assigned to multiple categories
label_counts = df.groupby("cleaned_text")["category"].nunique()

conflicting_messages = label_counts[label_counts > 1].index

conflict_count = len(conflicting_messages)

# Remove ambiguous examples
df = df[
    ~df["cleaned_text"].isin(conflicting_messages)
].copy()

print(f"Conflicting messages removed: {conflict_count}")


# ==========================================
# 7. REMOVE DUPLICATE MESSAGES
# ==========================================

before_duplicates = len(df)

# Keep one occurrence of each normalized message
df = df.drop_duplicates(
    subset=["cleaned_text"],
    keep="first"
).copy()

duplicates_removed = before_duplicates - len(df)

print(f"Duplicate messages removed: {duplicates_removed}")


# ==========================================
# 8. VALIDATE CATEGORY COUNTS
# ==========================================

category_counts = df["category"].value_counts()

print("\nCategory distribution after cleaning:")
print(category_counts)

# Ensure every category has enough samples for stratification
if category_counts.min() < 2:
    raise ValueError(
        "A category has fewer than 2 samples. "
        "Cannot perform stratified train/test splitting."
    )


# ==========================================
# 9. TRAIN / TEST SPLIT
# ==========================================

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["category"]
)


# ==========================================
# 10. SAVE PROCESSED DATASETS
# ==========================================

train_path = PROCESSED_DIR / "train.csv"
test_path = PROCESSED_DIR / "test.csv"
full_path = PROCESSED_DIR / "cleaned_tickets.csv"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
df.to_csv(full_path, index=False)


# ==========================================
# 11. GENERATE PREPROCESSING SUMMARY
# ==========================================

summary = {
    "original_records": len(pd.read_csv(RAW_PATH)),
    "cleaned_records": len(df),
    "training_records": len(train_df),
    "testing_records": len(test_df),
    "duplicates_removed": duplicates_removed,
    "conflicting_messages_removed": conflict_count,
    "total_categories": df["category"].nunique(),
    "total_intents": df["intent"].nunique()
}

print("\n========== PREPROCESSING SUMMARY ==========")

for key, value in summary.items():
    print(f"{key}: {value}")


# ==========================================
# 12. VERIFY SPLIT DISTRIBUTION
# ==========================================

print("\n--- TRAINING CATEGORY DISTRIBUTION ---")
print(train_df["category"].value_counts())

print("\n--- TESTING CATEGORY DISTRIBUTION ---")
print(test_df["category"].value_counts())


# ==========================================
# 13. FINAL VALIDATION
# ==========================================

assert len(train_df) + len(test_df) == len(df)

assert set(train_df["cleaned_text"]).isdisjoint(
    set(test_df["cleaned_text"])
)

assert train_df["category"].nunique() == df["category"].nunique()
assert test_df["category"].nunique() == df["category"].nunique()

print("\nAll validation checks passed!")

print("\nSaved files:")
print(train_path)
print(test_path)
print(full_path)

print("\n========== RIZZOLVE PREPROCESSING COMPLETED ==========")
