
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test.csv"


def main():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("\n========== RIZZOLVE DATASET AUDIT ==========\n")

    # 1. Dataset sizes
    print("TRAINING RECORDS:", len(train))
    print("TESTING RECORDS:", len(test))

    # 2. Category distributions
    print("\n--- TRAINING CATEGORY DISTRIBUTION ---")
    print(train["category"].value_counts())

    print("\n--- TEST CATEGORY DISTRIBUTION ---")
    print(test["category"].value_counts())

    # 3. Exact text overlap
    train_text = set(train["cleaned_text"].astype(str))
    test_text = set(test["cleaned_text"].astype(str))

    overlap = train_text.intersection(test_text)

    print("\n--- TEXT OVERLAP ---")
    print("Exact overlapping messages:", len(overlap))

    # 4. Intent overlap
    if "intent" in train.columns and "intent" in test.columns:

        train_intents = set(train["intent"].dropna().astype(str))
        test_intents = set(test["intent"].dropna().astype(str))

        shared = train_intents.intersection(test_intents)

        print("\n--- INTENT OVERLAP ---")
        print("Training intents:", len(train_intents))
        print("Testing intents:", len(test_intents))
        print("Shared intents:", len(shared))
        print("Unseen test intents:", len(test_intents - train_intents))

        print("\nShared intent examples:")
        for intent in sorted(shared)[:15]:
            print("-", intent)

    else:
        print("\nIntent column not found.")

    # 5. Category and intent relationship
    if "intent" in train.columns:

        print("\n--- INTENTS PER CATEGORY ---")

        print(
            train.groupby("category")["intent"]
            .nunique()
            .sort_values()
            .to_string()
        )

    # 6. Duplicate checks
    print("\n--- DUPLICATE CHECK ---")

    print(
        "Training duplicate messages:",
        train["cleaned_text"].duplicated().sum()
    )

    print(
        "Testing duplicate messages:",
        test["cleaned_text"].duplicated().sum()
    )

    print("\n========== AUDIT COMPLETED ==========\n")


if __name__ == "__main__":
    main()
