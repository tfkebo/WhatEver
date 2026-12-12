from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.text_processing import clean_text

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT_DIR / "data" / "raw" / "customer_support_tickets.csv"
INDEX_PATH = ROOT_DIR / "models" / "reply_index.joblib"

_index_cache = None


def build_reply_index(save: bool = True) -> dict:
    """Build a TF-IDF retrieval index over historical support responses."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_PATH}")

    df = pd.read_csv(RAW_PATH, usecols=["instruction", "category", "intent", "response"])
    df = df.dropna(subset=["instruction", "response"]).copy()
    df["cleaned_text"] = df["instruction"].apply(clean_text)
    df["category"] = df["category"].astype(str).str.strip().str.upper()
    df["intent"] = df["intent"].fillna("unknown").astype(str).str.strip()
    df["response"] = df["response"].astype(str).str.strip()
    df = df[(df["cleaned_text"] != "") & (df["response"] != "")]
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df["cleaned_text"])

    payload = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "records": df[["instruction", "category", "intent", "response"]].to_dict(orient="records"),
    }

    if save:
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, INDEX_PATH)

    return payload


def get_reply_index() -> dict:
    """Load and cache the reply retrieval index."""
    global _index_cache
    if _index_cache is None:
        if INDEX_PATH.exists():
            _index_cache = joblib.load(INDEX_PATH)
        else:
            _index_cache = build_reply_index(save=True)
    return _index_cache


def suggest_replies(
    text: str,
    category: Optional[str] = None,
    top_k: int = 3,
) -> list[dict]:
    """
    Retrieve the top-k most similar historical support responses for a customer message.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    index = get_reply_index()
    query_vec = index["vectorizer"].transform([cleaned])
    sims = cosine_similarity(query_vec, index["matrix"]).ravel()

    # Slightly boost matches in the predicted category when available
    if category:
        cat_upper = category.strip().upper()
        for i, rec in enumerate(index["records"]):
            if rec["category"] == cat_upper:
                sims[i] *= 1.15

    top_indices = sims.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        rec = index["records"][int(idx)]
        results.append({
            "matched_question": rec["instruction"],
            "suggested_reply": rec["response"],
            "category": rec["category"],
            "intent": rec["intent"],
            "similarity": round(float(sims[idx]), 4),
        })
    return results
