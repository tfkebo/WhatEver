# Rizzolve — Customer Support Ticket Intelligence

Rizzolve is a Python and Streamlit application that helps customer support teams analyze incoming support messages across three independent dimensions:

1. **Ticket Category Classification** (supervised ML: Word + Character TF-IDF + Logistic Regression)
2. **Customer Sentiment Analysis** (VADER Sentiment)
3. **Ticket Priority Assessment** (transparent, rule-based business engine)

Analyzed tickets are stored in SQLite (`data/rizzolve.db`) and surfaced through a Dashboard, Analyze Ticket view, Ticket History, and About page.

---

## Technology Stack

- **Python 3.13**
- **Streamlit** (web UI)
- **Scikit-learn** (TF-IDF, `FeatureUnion`, Logistic Regression)
- **vaderSentiment** (lexicon-based sentiment analysis)
- **Pandas** (data processing)
- **SQLite** (ticket persistence)
- **Joblib** (model serialization)
- **Plotly** (dashboard charts)
- **Pytest** (automated testing)

---

## Architecture

- `src/text_processing.py` — Shared `clean_text()` normalization used identically during training and inference.
- `src/preprocess_data.py` — Loads raw Bitext dataset, normalizes text, removes conflicting/duplicate messages, and creates a stratified 80/20 train/test split (`random_state=42`).
- `src/train_model.py` — Trains and compares Word-only TF-IDF vs. Word + Character TF-IDF + Logistic Regression on both the random-split test set and the separate manual evaluation set (`data/manual_test.csv`).
- `src/analyzer.py` — Orchestrates category prediction (with low-confidence flagging at `< 0.50`), VADER sentiment analysis, and rule-based priority assignment.
- `src/database.py` — SQLite CRUD operations (`init_db`, `save_ticket`, `get_all_tickets`, `get_ticket_by_id`, `get_dashboard_stats`, `delete_ticket`).
- `app.py` — Streamlit application with 4 sections: Dashboard, Analyze Ticket, Ticket History, About.

---

## Dataset & Preprocessing

- **Source**: Bitext Gen AI Chatbot Customer Support Dataset (`data/raw/customer_support_tickets.csv`, 26,872 records).
- **Columns used**: `instruction` (renamed to `text`), `category` (11 classes), `intent` (27 intents, retained for audit/analysis only, not used as an input feature).
- **Cleaning**: 2,800 duplicate normalized messages removed -> **24,072** records remaining (**19,257** train / **4,815** test).
- **Important Limitation**: The dataset is synthetic/generated, and all 27 intents appear in both train and test splits. Random-split metrics therefore measure in-distribution fit, not generalisation to unseen intents or real-world customer language.

---

## Model Training & Evaluation

### Controlled Model Comparison

| Model | Random Split Acc | Random Split Macro F1 | Manual Test Acc (n=100) | Manual Test Macro F1 (n=100) |
| :--- | :---: | :---: | :---: | :---: |
| Word TF-IDF + Logistic Regression | 0.9973 | 0.9974 | 0.6500 | 0.6710 |
| **Word + Char TF-IDF + Logistic Regression** | **1.0000** | **1.0000** | **0.7400** | **0.7576** |

- **Selected Model**: `word_char_tfidf_logreg` (Word 1–2 grams + Character `char_wb` 3–5 grams + Logistic Regression).
- **Why**: Adding character n-grams improved generalisation on informal, misspelled, and abbreviated manual messages (`data/manual_test.csv`) by **+9.00% accuracy** and **+8.66% Macro F1**.
- **Uncertainty Handling**: Predictions with top probability `< 0.50` are flagged as low-confidence for human review, and the top 3 category probabilities are always displayed. No keyword overrides are used to alter ML predictions.

---

## Sentiment Analysis & Priority Engine

- **Sentiment**: VADER (`compound >= 0.05` Positive, `<= -0.05` Negative, else Neutral). Evaluated on `data/sentiment_test.csv` (18 examples): **77.78% accuracy** (Macro F1: 0.76).
- **Priority**: Rule-based (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) using explicit patterns for security/account compromise, unauthorized transactions, delivery delays (including duration), service outages, and supporting sentiment signals, always returning a human-readable `priority_reason`.

---

## Running the Project

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Preprocess data
.\venv\Scripts\python.exe -m src.preprocess_data

# 4. Train and compare models
.\venv\Scripts\python.exe -m src.train_model

# 5. Run tests
.\venv\Scripts\python.exe -m pytest -v

# 6. Launch Streamlit app
.\venv\Scripts\streamlit.exe run app.py
```
