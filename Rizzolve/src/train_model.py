from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from src.text_processing import clean_text

# ============================================================
# RIZZOLVE - MACHINE LEARNING MODEL TRAINING & COMPARISON
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test.csv"
MANUAL_TEST_PATH = ROOT_DIR / "data" / "manual_test.csv"

MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "ticket_classifier.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
CONFUSION_PATH = MODEL_DIR / "confusion_matrix.csv"
REPORT_PATH = MODEL_DIR / "classification_report.csv"
COMPARISON_PATH = MODEL_DIR / "model_comparison.json"
MANUAL_REPORT_PATH = MODEL_DIR / "manual_evaluation_report.json"
MANUAL_MISCLASSIFIED_PATH = MODEL_DIR / "manual_misclassified.csv"
MANUAL_CONFUSION_PATH = MODEL_DIR / "manual_confusion_matrix.csv"


def load_data():
    """Load and validate processed train and test splits."""
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Testing data not found: {TEST_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    required_columns = {"cleaned_text", "category"}
    for name, df in [("Training", train_df), ("Testing", test_df)]:
        missing = required_columns - set(df.columns)
        if missing:
            raise ValueError(f"{name} dataset is missing columns: {missing}")

    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.dropna(subset=["cleaned_text", "category"]).copy()
        cleaned["cleaned_text"] = cleaned["cleaned_text"].astype(str)
        cleaned["category"] = cleaned["category"].astype(str).str.strip().str.upper()
        return cleaned[cleaned["cleaned_text"].str.strip() != ""].copy()

    train_df = _prepare(train_df)
    test_df = _prepare(test_df)

    X_train, y_train = train_df["cleaned_text"], train_df["category"]
    X_test, y_test = test_df["cleaned_text"], test_df["category"]

    if set(y_train.unique()) != set(y_test.unique()):
        raise ValueError("Training and testing category sets do not match.")
    if y_train.nunique() != 11:
        raise ValueError(f"Expected 11 categories, found {y_train.nunique()}.")

    return X_train, y_train, X_test, y_test


def load_manual_test():
    """Load and normalize the separate manual evaluation dataset."""
    if not MANUAL_TEST_PATH.exists():
        raise FileNotFoundError(f"Manual test data not found: {MANUAL_TEST_PATH}")

    df = pd.read_csv(MANUAL_TEST_PATH)
    df = df.dropna(subset=["text", "expected_category"]).copy()
    df["text"] = df["text"].astype(str)
    df["cleaned_text"] = df["text"].apply(clean_text)
    df["expected_category"] = df["expected_category"].astype(str).str.strip().str.upper()
    df = df[df["cleaned_text"] != ""].copy()
    return df


def build_word_baseline() -> Pipeline:
    """Model A: Word-level TF-IDF (unigrams + bigrams) + Logistic Regression."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            ),
        ),
    ])


def build_word_char_model() -> Pipeline:
    """Model B: Word-level + Character-level TF-IDF + Logistic Regression."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=50000,
                min_df=3,
                sublinear_tf=True,
            ),
        ),
    ])
    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                C=2.0,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            ),
        ),
    ])


def evaluate_predictions(y_true, y_pred, labels) -> dict:
    """Compute standard classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


def main():
    print("\n========== RIZZOLVE MODEL TRAINING & COMPARISON ==========")
    X_train, y_train, X_test, y_test = load_data()
    manual_df = load_manual_test()
    labels = sorted(y_train.unique().tolist())

    print(f"Training records: {len(X_train)}")
    print(f"Random-split test records: {len(X_test)}")
    print(f"Manual test records: {len(manual_df)}")

    candidates = {
        "word_tfidf_logreg": build_word_baseline(),
        "word_char_tfidf_logreg": build_word_char_model(),
    }

    comparison = {}
    trained_models = {}

    for name, pipeline in candidates.items():
        print(f"\n--- Training {name} ---")
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        test_pred = pipeline.predict(X_test)
        test_metrics = evaluate_predictions(y_test, test_pred, labels)

        manual_pred = pipeline.predict(manual_df["cleaned_text"])
        manual_probs = pipeline.predict_proba(manual_df["cleaned_text"]).max(axis=1)
        manual_metrics = evaluate_predictions(
            manual_df["expected_category"], manual_pred, labels
        )

        comparison[name] = {
            "random_split": {
                "accuracy": test_metrics["accuracy"],
                "macro_precision": test_metrics["macro_precision"],
                "macro_recall": test_metrics["macro_recall"],
                "macro_f1": test_metrics["macro_f1"],
                "weighted_f1": test_metrics["weighted_f1"],
            },
            "manual_test": {
                "accuracy": manual_metrics["accuracy"],
                "macro_precision": manual_metrics["macro_precision"],
                "macro_recall": manual_metrics["macro_recall"],
                "macro_f1": manual_metrics["macro_f1"],
                "weighted_f1": manual_metrics["weighted_f1"],
                "mean_confidence": float(manual_probs.mean()),
            },
        }

        print(
            f"Random split -> Acc: {test_metrics['accuracy']:.4f}, Macro F1: {test_metrics['macro_f1']:.4f}"
        )
        print(
            f"Manual test  -> Acc: {manual_metrics['accuracy']:.4f}, Macro F1: {manual_metrics['macro_f1']:.4f}"
        )

    # Select best model based on manual test Macro F1 (generalisation to realistic text)
    best_name = max(
        comparison,
        key=lambda k: (
            comparison[k]["manual_test"]["macro_f1"],
            comparison[k]["manual_test"]["accuracy"],
        ),
    )
    best_model = trained_models[best_name]
    print(f"\nSelected model: {best_name}")

    # Save selected model
    joblib.dump(best_model, MODEL_PATH)

    # Save manual evaluation metrics as primary reported metrics in evaluation_metrics.json
    # (reflects realistic generalisation on unseen human-written messages, n=100)
    manual_pred = best_model.predict(manual_df["cleaned_text"])
    manual_probs = best_model.predict_proba(manual_df["cleaned_text"]).max(axis=1)
    manual_metrics = evaluate_predictions(
        manual_df["expected_category"], manual_pred, labels
    )

    metrics_payload = {
        "selected_model": best_name,
        "evaluation_dataset": "data/manual_test.csv",
        "accuracy": manual_metrics["accuracy"],
        "macro_precision": manual_metrics["macro_precision"],
        "macro_recall": manual_metrics["macro_recall"],
        "macro_f1": manual_metrics["macro_f1"],
        "weighted_f1": manual_metrics["weighted_f1"],
        "training_records": int(len(X_train)),
        "testing_records": int(len(manual_df)),
        "categories": labels,
        "classification_report": manual_metrics["classification_report"],
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=4), encoding="utf-8")

    # Save random-split confusion matrix & classification report
    best_test_pred = best_model.predict(X_test)
    best_test_metrics = evaluate_predictions(y_test, best_test_pred, labels)
    cm = confusion_matrix(y_test, best_test_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(CONFUSION_PATH)
    pd.DataFrame(best_test_metrics["classification_report"]).transpose().to_csv(REPORT_PATH)

    # Save comparison report
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=4), encoding="utf-8")

    manual_report = {
        "selected_model": best_name,
        "total_examples": int(len(manual_df)),
        "category_distribution": manual_df["expected_category"].value_counts().to_dict(),
        "accuracy": manual_metrics["accuracy"],
        "macro_precision": manual_metrics["macro_precision"],
        "macro_recall": manual_metrics["macro_recall"],
        "macro_f1": manual_metrics["macro_f1"],
        "weighted_f1": manual_metrics["weighted_f1"],
        "classification_report": manual_metrics["classification_report"],
    }
    MANUAL_REPORT_PATH.write_text(json.dumps(manual_report, indent=4), encoding="utf-8")

    manual_cm = confusion_matrix(
        manual_df["expected_category"], manual_pred, labels=labels
    )
    pd.DataFrame(manual_cm, index=labels, columns=labels).to_csv(MANUAL_CONFUSION_PATH)

    misclassified = manual_df.copy()
    misclassified["predicted_category"] = manual_pred
    misclassified["confidence"] = manual_probs.round(4)
    misclassified = misclassified[
        misclassified["expected_category"] != misclassified["predicted_category"]
    ][["text", "expected_category", "predicted_category", "confidence"]]
    misclassified.to_csv(MANUAL_MISCLASSIFIED_PATH, index=False)

    print(f"Misclassified manual examples: {len(misclassified)} / {len(manual_df)}")
    print("Artifacts saved to models/.")


if __name__ == "__main__":
    main()
