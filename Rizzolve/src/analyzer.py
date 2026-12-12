
import re
from pathlib import Path

import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.text_processing import clean_text

# ============================================================
# RIZZOLVE - TICKET INTELLIGENCE ENGINE
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "ticket_classifier.joblib"

LOW_CONFIDENCE_THRESHOLD = 0.50

_model = None
sentiment_analyzer = SentimentIntensityAnalyzer()


def get_model():
    """Lazily load and cache the trained classification pipeline."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run python -m src.train_model first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


# ============================================================
# 3. CATEGORY CLASSIFICATION
# ============================================================

def predict_category(text: str) -> dict:
    """Predict ticket category using the trained ML pipeline and flag low-confidence outputs."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    processed_text = clean_text(text)
    if not processed_text:
        raise ValueError("Ticket text contains no analyzable tokens.")

    clf = get_model()
    probabilities = clf.predict_proba([processed_text])[0]
    ranked_indices = probabilities.argsort()[::-1]

    alternatives = [
        {
            "category": str(clf.classes_[index]),
            "score": round(float(probabilities[index]), 4),
        }
        for index in ranked_indices[:3]
    ]

    model_category = str(clf.classes_[ranked_indices[0]])
    model_confidence = round(float(probabilities[ranked_indices[0]]), 4)
    is_low_confidence = model_confidence < LOW_CONFIDENCE_THRESHOLD
    confidence_note = (
        "Low confidence prediction; human review recommended."
        if is_low_confidence
        else "Prediction confidence is above review threshold."
    )

    return {
        "category": model_category,
        "confidence": model_confidence,
        "model_category": model_category,
        "model_confidence": model_confidence,
        "classification_method": "Machine Learning",
        "is_low_confidence": is_low_confidence,
        "confidence_note": confidence_note,
        "alternatives": alternatives,
    }


# ============================================================
# 4. SENTIMENT ANALYSIS
# ============================================================

def analyze_sentiment(text):

    scores = sentiment_analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "sentiment": sentiment,
        "compound_score": round(compound, 4),
        "positive_score": round(scores["pos"], 4),
        "negative_score": round(scores["neg"], 4),
        "neutral_score": round(scores["neu"], 4)
    }


# ============================================================
# 5. PRIORITY DETECTION
# ============================================================

CRITICAL_PATTERNS = [
    r"\bfraud\b",
    r"\bhacked\b",
    r"\baccount compromised\b",
    r"\baccount has been compromised\b",
    r"\bunauthorized access\b",
    r"\bunauthorized transaction\b",
    r"\bdata breach\b",
    r"\bidentity theft\b",
    r"\bstolen account\b",
    r"\bstolen identity\b",
]

HIGH_PATTERNS = [
    r"\burgent\b",
    r"\basap\b",
    r"\bimmediately\b",
    r"\bcharged twice\b",
    r"\bdouble charged\b",
    r"\bmoney missing\b",
    r"\bpayment failed\b",
    r"\bcannot access\b",
    r"\bcan't access\b",
    r"\bservice down\b",
    r"\blocked out\b",
    r"\bnot received\b",
    r"\bhave not received\b",
    r"\bhaven't received\b",
    r"\bnever received\b",
    r"\bnot arrived\b",
    r"\bdelivery overdue\b",
    r"\bpackage delayed\b",
    r"\bproduct delayed\b",
    r"\bdelivery delayed\b",
    r"\bdelayed by \d+ days?\b",
    r"\b\d+ days? delayed\b",
    r"\bwaiting for \d+ days?\b",
]

MEDIUM_PATTERNS = [
    r"\bdelay\b",
    r"\blate delivery\b",
    r"\bnot working\b",
    r"\bwrong order\b",
    r"\bincorrect\b",
    r"\bdamaged\b",
    r"\bproblem\b",
    r"\bissue\b",
    r"\bdisappointed\b",
]


def matches_any(text, patterns):
    return any(re.search(pattern, text) for pattern in patterns)


def determine_priority(text, sentiment):

    normalized_text = clean_text(text)

    # Critical security and fraud issues
    if matches_any(normalized_text, CRITICAL_PATTERNS):
        return {
            "priority": "CRITICAL",
            "reason": "Potential security, account compromise or fraud issue."
        }

    # Significant delivery delays
    long_delay = re.search(
        r"\b(?:delayed by |by )?(\d+)\s+days?\s+delayed\b|"
        r"\bdelayed by\s+(\d+)\s+days?\b",
        normalized_text
    )

    if long_delay:
        groups = [value for value in long_delay.groups() if value]
        if groups and int(groups[0]) >= 3:
            return {
                "priority": "HIGH",
                "reason": "Product delivery has been delayed for several days."
            }

    # Other urgent issues
    if matches_any(normalized_text, HIGH_PATTERNS):
        return {
            "priority": "HIGH",
            "reason": "Urgent request or significant customer service issue."
        }

    if sentiment["compound_score"] <= -0.6:
        return {
            "priority": "HIGH",
            "reason": "Strong negative customer sentiment."
        }

    if matches_any(normalized_text, MEDIUM_PATTERNS):
        return {
            "priority": "MEDIUM",
            "reason": "Customer reported a service or order issue."
        }

    if sentiment["compound_score"] <= -0.2:
        return {
            "priority": "MEDIUM",
            "reason": "Negative customer sentiment."
        }

    return {
        "priority": "LOW",
        "reason": "No explicit urgent issue detected."
    }


# ============================================================
# 6. COMPLETE TICKET ANALYSIS
# ============================================================

def analyze_ticket(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a valid ticket message.")

    text = text.strip()

    category_result = predict_category(text)
    sentiment_result = analyze_sentiment(text)
    priority_result = determine_priority(text, sentiment_result)

    return {
        "ticket_text": text,
        "category": category_result["category"],
        "confidence": category_result["confidence"],
        "model_category": category_result["model_category"],
        "classification_method": category_result["classification_method"],
        "is_low_confidence": category_result["is_low_confidence"],
        "confidence_note": category_result["confidence_note"],
        "category_alternatives": category_result["alternatives"],
        "sentiment": sentiment_result["sentiment"],
        "sentiment_scores": sentiment_result,
        "priority": priority_result["priority"],
        "priority_reason": priority_result["reason"],
    }


# ============================================================
# 7. MANUAL TESTING
# ============================================================

if __name__ == "__main__":

    samples = [
        "I have not received my product its been 7 days delayed",
        "I was charged twice for the same order.",
        "Someone hacked my account and accessed my personal information.",
        "My package arrived damaged.",
        "I want to know the current status of my order.",
        "Thank you for resolving my payment issue. Excellent service!"
    ]

    for number, ticket in enumerate(samples, start=1):

        result = analyze_ticket(ticket)

        print(f"\n========== TICKET {number} ==========")
        print("Message:", result["ticket_text"])
        print("Category:", result["category"])
        print("Classification method:", result["classification_method"])
        print("Model confidence:", f"{result['confidence'] * 100:.2f}%")
        print("Model prediction:", result["model_category"])

        print("Top predictions:")
        for prediction in result["category_alternatives"]:
            print(
                f"  {prediction['category']}: "
                f"{prediction['score'] * 100:.2f}%"
            )

        print("Sentiment:", result["sentiment"])
        print("Priority:", result["priority"])
        print("Reason:", result["priority_reason"])
