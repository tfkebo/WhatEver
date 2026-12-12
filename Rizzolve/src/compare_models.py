import json
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def build_word_tfidf(ngram_range=(1, 2), max_features=30000, min_df=2, max_df=0.95):
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )


def build_word_char_tfidf(max_features=30000):
    return FeatureUnion([
        ("word", build_word_tfidf(ngram_range=(1, 2), max_features=max_features)),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=max_features,
                min_df=3,
                sublinear_tf=True,
            ),
        ),
    ])


def main():
    df = pd.read_csv(TRAIN_PATH).dropna(subset=["cleaned_text", "category"]).copy()
    X = df["cleaned_text"].astype(str)
    y = df["category"].astype(str).str.strip().str.upper()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]

    configs = {
        "LogReg_Word_1gram_C1": Pipeline([
            ("tfidf", build_word_tfidf(ngram_range=(1, 1), max_features=20000)),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")),
        ]),
        "LogReg_Word_1_2gram_C1": Pipeline([
            ("tfidf", build_word_tfidf(ngram_range=(1, 2), max_features=30000)),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")),
        ]),
        "LogReg_WordChar_C2": Pipeline([
            ("tfidf", build_word_char_tfidf(max_features=30000)),
            ("clf", LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", solver="lbfgs")),
        ]),
        "MultinomialNB_Word_1_2gram_a0.5": Pipeline([
            ("tfidf", build_word_tfidf(ngram_range=(1, 2), max_features=30000)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "MultinomialNB_WordChar_a0.5": Pipeline([
            ("tfidf", build_word_char_tfidf(max_features=30000)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "LinearSVC_Word_1_2gram_C1": Pipeline([
            ("tfidf", build_word_tfidf(ngram_range=(1, 2), max_features=30000)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3)),
        ]),
        "LinearSVC_WordChar_C1": Pipeline([
            ("tfidf", build_word_char_tfidf(max_features=30000)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3)),
        ]),
    }

    rows = []
    for name, pipe in configs.items():
        print(f"Running 5-fold CV for {name}...")
        res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        row = {
            "model": name,
            "cv_accuracy": round(float(res["test_accuracy"].mean()), 4),
            "cv_macro_precision": round(float(res["test_precision_macro"].mean()), 4),
            "cv_macro_recall": round(float(res["test_recall_macro"].mean()), 4),
            "cv_macro_f1": round(float(res["test_f1_macro"].mean()), 4),
            "cv_weighted_f1": round(float(res["test_f1_weighted"].mean()), 4),
        }
        rows.append(row)
        print(f"  -> Acc: {row['cv_accuracy']:.4f}, Macro F1: {row['cv_macro_f1']:.4f}")

    results_df = pd.DataFrame(rows).sort_values(by="cv_macro_f1", ascending=False)
    results_df.to_csv(MODEL_DIR / "cv_comparison.csv", index=False)
    (MODEL_DIR / "cv_comparison.json").write_text(
        json.dumps(rows, indent=4), encoding="utf-8"
    )
    print("\nSaved CV comparison to models/cv_comparison.csv")


if __name__ == "__main__":
    main()
