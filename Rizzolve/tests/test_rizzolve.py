import pytest

from src import analyzer, database
from src.reply_assistant import suggest_replies
from src.text_processing import clean_text


# ============================================================
# 1. TEXT PREPROCESSING TESTS
# ============================================================

def test_clean_text_uppercase_and_whitespace():
    assert clean_text("  HELLO   WORLD  ") == "hello world"


def test_clean_text_urls_and_html():
    raw = "Check <a href='https://example.com'>this</a> at https://test.com/abc please"
    assert clean_text(raw) == "check this at please"


def test_clean_text_preserves_apostrophes_and_negation():
    raw = "I can't login and haven't received my order, not happy!"
    cleaned = clean_text(raw)
    assert "can't" in cleaned
    assert "haven't" in cleaned
    assert "not" in cleaned


def test_clean_text_handles_empty_and_none():
    assert clean_text("") == ""
    assert clean_text(None) == ""


# ============================================================
# 2. CLASSIFICATION TESTS
# ============================================================

def test_predict_category_structure_and_bounds():
    result = analyzer.predict_category("where is my package? tracking hasnt updated")
    assert isinstance(result["category"], str)
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["alternatives"]) == 3
    assert result["classification_method"] == "Machine Learning"
    assert isinstance(result["is_low_confidence"], bool)


def test_predict_category_empty_raises():
    with pytest.raises(ValueError):
        analyzer.predict_category("   ")


def test_predict_category_low_confidence_flag():
    # Very short / ambiguous input should either have low confidence or valid flag
    result = analyzer.predict_category("help")
    assert result["is_low_confidence"] == (result["confidence"] < analyzer.LOW_CONFIDENCE_THRESHOLD)


# ============================================================
# 3. SENTIMENT TESTS
# ============================================================

def test_sentiment_positive():
    res = analyzer.analyze_sentiment("Thank you, I am very happy with your service!")
    assert res["sentiment"] == "Positive"
    assert res["compound_score"] >= 0.05


def test_sentiment_negative():
    res = analyzer.analyze_sentiment("Worst customer support ever, terrible experience.")
    assert res["sentiment"] == "Negative"
    assert res["compound_score"] <= -0.05


def test_sentiment_neutral():
    res = analyzer.analyze_sentiment("Where can I find my invoice?")
    assert res["sentiment"] == "Neutral"
    assert -0.05 < res["compound_score"] < 0.05


# ============================================================
# 4. PRIORITY ENGINE TESTS
# ============================================================

def test_priority_critical_account_compromise():
    sentiment = analyzer.analyze_sentiment("Someone hacked my account")
    res = analyzer.determine_priority("Someone hacked my account", sentiment)
    assert res["priority"] == "CRITICAL"


def test_priority_critical_unauthorized_transaction():
    sentiment = analyzer.analyze_sentiment("There is an unauthorized transaction on my account")
    res = analyzer.determine_priority("There is an unauthorized transaction on my account", sentiment)
    assert res["priority"] == "CRITICAL"


def test_priority_high_delayed_delivery():
    msg = "My order has been delayed by 7 days"
    sentiment = analyzer.analyze_sentiment(msg)
    res = analyzer.determine_priority(msg, sentiment)
    assert res["priority"] == "HIGH"


def test_priority_high_double_charge():
    msg = "I was charged twice for the same purchase"
    sentiment = analyzer.analyze_sentiment(msg)
    res = analyzer.determine_priority(msg, sentiment)
    assert res["priority"] == "HIGH"


def test_priority_medium_damaged_item():
    msg = "My package arrived damaged"
    sentiment = analyzer.analyze_sentiment(msg)
    res = analyzer.determine_priority(msg, sentiment)
    assert res["priority"] == "MEDIUM"


def test_priority_low_general_inquiry():
    msg = "What payment methods do you accept?"
    sentiment = analyzer.analyze_sentiment(msg)
    res = analyzer.determine_priority(msg, sentiment)
    assert res["priority"] == "LOW"


# ============================================================
# 5. DATABASE & INTEGRATION TESTS (isolated temp DB)
# ============================================================

def test_database_and_integration_workflow(tmp_path, monkeypatch):
    temp_db = tmp_path / "test_rizzolve.db"
    monkeypatch.setattr(database, "DATABASE_PATH", temp_db)

    database.init_db()
    assert database.get_all_tickets() == []

    analysis = analyzer.analyze_ticket("hey its been 7 days and i still havent recieved my order")
    ticket_id = database.save_ticket(analysis)
    assert isinstance(ticket_id, int) and ticket_id > 0

    fetched = database.get_ticket_by_id(ticket_id)
    assert fetched is not None
    assert fetched["category"] == analysis["category"]
    assert fetched["priority"] == analysis["priority"]

    all_tickets = database.get_all_tickets()
    assert len(all_tickets) == 1

    deleted = database.delete_ticket(ticket_id)
    assert deleted is True
    assert database.get_all_tickets() == []


def test_reply_assistant_retrieves_relevant_responses():
    results = suggest_replies(
        "hey its been 7 days and i still havent recieved my order",
        category="DELIVERY",
        top_k=3,
    )
    assert len(results) == 3
    assert results[0]["suggested_reply"]
    assert results[0]["similarity"] > 0.0
