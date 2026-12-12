
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# RIZZOLVE - DATABASE MANAGEMENT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
DATABASE_PATH = DATA_DIR / "rizzolve.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. DATABASE CONNECTION
# ============================================================

def get_connection():
    """
    Create and return a SQLite database connection.
    """

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ============================================================
# 2. INITIALIZE DATABASE
# ============================================================

def init_db():
    """
    Create the tickets table if it does not already exist.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tickets (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                ticket_text TEXT NOT NULL,

                category TEXT NOT NULL,

                confidence REAL NOT NULL,

                sentiment TEXT NOT NULL,

                compound_score REAL,

                positive_score REAL,

                negative_score REAL,

                neutral_score REAL,

                priority TEXT NOT NULL,

                priority_reason TEXT,

                created_at TEXT NOT NULL

            )
        """)

        connection.commit()

    finally:
        connection.close()


# ============================================================
# 3. SAVE ANALYZED TICKET
# ============================================================

def save_ticket(analysis):
    """
    Save the result returned by analyze_ticket().
    Returns the newly created ticket ID.
    """

    sentiment_scores = analysis.get("sentiment_scores", {})

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO tickets (
                ticket_text,
                category,
                confidence,
                sentiment,
                compound_score,
                positive_score,
                negative_score,
                neutral_score,
                priority,
                priority_reason,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis["ticket_text"],
            analysis["category"],
            analysis["confidence"],
            analysis["sentiment"],
            sentiment_scores.get("compound_score"),
            sentiment_scores.get("positive_score"),
            sentiment_scores.get("negative_score"),
            sentiment_scores.get("neutral_score"),
            analysis["priority"],
            analysis["priority_reason"],
            datetime.now(timezone.utc).isoformat()
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


# ============================================================
# 4. FETCH ALL TICKETS
# ============================================================

def get_all_tickets(limit=None):
    """
    Retrieve stored tickets, newest first.

    If limit is supplied, return only that many records.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        if limit is not None:
            if not isinstance(limit, int) or limit <= 0:
                raise ValueError("Limit must be a positive integer.")

            cursor.execute("""
                SELECT *
                FROM tickets
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))

        else:
            cursor.execute("""
                SELECT *
                FROM tickets
                ORDER BY id DESC
            """)

        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


# ============================================================
# 5. FETCH ONE TICKET
# ============================================================

def get_ticket_by_id(ticket_id):
    """
    Retrieve a specific ticket using its database ID.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM tickets
            WHERE id = ?
        """, (ticket_id,))

        row = cursor.fetchone()

        return dict(row) if row else None

    finally:
        connection.close()


# ============================================================
# 6. DASHBOARD STATISTICS
# ============================================================

def get_dashboard_stats():
    """
    Return summary statistics for the dashboard.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_tickets,

                SUM(CASE
                    WHEN priority = 'CRITICAL' THEN 1
                    ELSE 0
                END) AS critical_tickets,

                SUM(CASE
                    WHEN priority = 'HIGH' THEN 1
                    ELSE 0
                END) AS high_priority_tickets,

                SUM(CASE
                    WHEN sentiment = 'Negative' THEN 1
                    ELSE 0
                END) AS negative_tickets

            FROM tickets
        """)

        summary = dict(cursor.fetchone())

        cursor.execute("""
            SELECT category, COUNT(*) AS count
            FROM tickets
            GROUP BY category
            ORDER BY count DESC
        """)

        category_counts = {
            row["category"]: row["count"]
            for row in cursor.fetchall()
        }

        cursor.execute("""
            SELECT sentiment, COUNT(*) AS count
            FROM tickets
            GROUP BY sentiment
        """)

        sentiment_counts = {
            row["sentiment"]: row["count"]
            for row in cursor.fetchall()
        }

        cursor.execute("""
            SELECT priority, COUNT(*) AS count
            FROM tickets
            GROUP BY priority
        """)

        priority_counts = {
            row["priority"]: row["count"]
            for row in cursor.fetchall()
        }

        return {
            "summary": summary,
            "category_counts": category_counts,
            "sentiment_counts": sentiment_counts,
            "priority_counts": priority_counts
        }

    finally:
        connection.close()


# ============================================================
# 7. DELETE A TICKET
# ============================================================

def delete_ticket(ticket_id):
    """
    Delete a ticket using its database ID.
    Returns True if a ticket was deleted.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            DELETE FROM tickets
            WHERE id = ?
        """, (ticket_id,))

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()


# ============================================================
# 8. DATABASE TEST
# ============================================================

if __name__ == "__main__":

    print("\n========== RIZZOLVE DATABASE TEST ==========\n")

    # Initialize database
    init_db()

    print("Database initialized successfully.")
    print(f"Database location: {DATABASE_PATH}")

    # Test ticket
    sample_analysis = {
        "ticket_text": "My order has not arrived and I need help.",
        "category": "DELIVERY",
        "confidence": 0.9876,
        "sentiment": "Negative",

        "sentiment_scores": {
            "compound_score": -0.4215,
            "positive_score": 0.0,
            "negative_score": 0.267,
            "neutral_score": 0.733
        },

        "priority": "MEDIUM",
        "priority_reason": "Customer reported a delivery issue."
    }

    # Save ticket
    ticket_id = save_ticket(sample_analysis)

    print(f"\nTest ticket saved. ID: {ticket_id}")

    # Retrieve ticket
    ticket = get_ticket_by_id(ticket_id)

    print("\nRetrieved ticket:")
    print(ticket)

    # Dashboard statistics
    stats = get_dashboard_stats()

    print("\nDashboard statistics:")
    print(stats)

    # Retrieve all tickets
    tickets = get_all_tickets()

    print(f"\nTotal stored tickets: {len(tickets)}")

    print("\n========== DATABASE TEST COMPLETED ==========\n")
