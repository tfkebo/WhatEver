
import pandas as pd

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/customer_support_tickets.csv")

print("\n========== RIZZOLVE DATASET INSPECTION ==========")


# ==========================================
# 2. FIRST FIVE RECORDS
# ==========================================

print("\n--- FIRST 5 RECORDS ---")
print(df.head().to_string())


# ==========================================
# 3. DATASET SHAPE
# ==========================================

print("\n--- DATASET SHAPE ---")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")


# ==========================================
# 4. COLUMN NAMES
# ==========================================

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())


# ==========================================
# 5. DATASET INFORMATION
# ==========================================

print("\n--- DATASET INFORMATION ---")
df.info()


# ==========================================
# 6. MISSING VALUES
# ==========================================

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())


# ==========================================
# 7. COMPLETE DUPLICATE RECORDS
# ==========================================

print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())


# ==========================================
# 8. CATEGORY DISTRIBUTION
# ==========================================

print("\n--- CATEGORY DISTRIBUTION ---")
print(df["category"].value_counts())


# ==========================================
# 9. INTENT DISTRIBUTION
# ==========================================

print("\n--- INTENT DISTRIBUTION ---")
print(df["intent"].value_counts())


# ==========================================
# 10. DUPLICATE CUSTOMER MESSAGES
# ==========================================

print("\n--- DUPLICATE INSTRUCTIONS ---")

duplicate_messages = df["instruction"].duplicated().sum()

print(f"Duplicate messages: {duplicate_messages}")


# ==========================================
# 11. CONFLICTING CATEGORY LABELS
# ==========================================

print("\n--- CONFLICTING LABELS ---")

instruction_labels = df.groupby("instruction")["category"].nunique()

conflicts = instruction_labels[instruction_labels > 1]

print(f"Messages with conflicting categories: {len(conflicts)}")

if len(conflicts) > 0:
    print("\nExamples of conflicting messages:")

    conflict_examples = df[
        df["instruction"].isin(conflicts.index)
    ]

    print(
        conflict_examples[
            ["instruction", "category"]
        ].head(10).to_string(index=False)
    )


# ==========================================
# 12. UNIQUE INTENTS PER CATEGORY
# ==========================================

print("\n--- INTENTS PER CATEGORY ---")

print(df.groupby("category")["intent"].nunique())


# ==========================================
# 13. CATEGORY AND INTENT MAPPING
# ==========================================

print("\n--- CATEGORY AND INTENT MAPPING ---")

print(
    df.groupby(["category", "intent"])
    .size()
    .to_string()
)


# ==========================================
# 14. SAMPLE CUSTOMER MESSAGES
# ==========================================

print("\n--- SAMPLE CUSTOMER MESSAGES ---")

for category in df["category"].unique():

    sample = df[df["category"] == category]["instruction"].iloc[0]

    print(f"\n{category}: {sample}")


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n========== FINAL DATASET SUMMARY ==========")

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Total categories: {df['category'].nunique()}")
print(f"Total intents: {df['intent'].nunique()}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate instructions: {duplicate_messages}")
print(f"Conflicting labels: {len(conflicts)}")

print("\n========== INSPECTION COMPLETED ==========")