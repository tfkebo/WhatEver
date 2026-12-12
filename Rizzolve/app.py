
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# ------------------------------------------------------------
# PROJECT CONFIGURATION
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.analyzer import analyze_ticket
from src.reply_assistant import suggest_replies
from src.database import (
    init_db,
    save_ticket,
    get_all_tickets,
    get_ticket_by_id,
    get_dashboard_stats,
    delete_ticket
)

st.set_page_config(
    page_title="Rizzolve | Support Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_db()


# ------------------------------------------------------------
# CUSTOM STYLING
# ------------------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 750;
        letter-spacing: -1px;
    }

    .sub-title {
        color: #9299A8;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }

    .metric-card {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        border-radius: 12px;
        padding: 18px;
    }

    .result-label {
        color: #9299A8;
        font-size: 0.85rem;
        margin-bottom: 5px;
    }

    .result-value {
        font-size: 1.5rem;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 16px;
        border-radius: 12px;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.15);
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "last_saved_ticket_id" not in st.session_state:
    st.session_state.last_saved_ticket_id = None


# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------

def format_percentage(value):
    return f"{value * 100:.1f}%" if value is not None else "N/A"


def priority_color(priority):
    colors = {
        "CRITICAL": "🔴",
        "HIGH": "🟠",
        "MEDIUM": "🟡",
        "LOW": "🟢"
    }
    return colors.get(priority, "⚪")


def load_ticket_dataframe():
    tickets = get_all_tickets()

    if not tickets:
        return pd.DataFrame()

    return pd.DataFrame(tickets)


# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------

with st.sidebar:

    st.markdown("# Rizzolve")
    st.caption("AI- Powered Customer Support Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Analyze Ticket",
            "Ticket History",
            "About"
        ],
        label_visibility="collapsed"
    )

   


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Overview of analyzed customer support tickets.'
        '</div>',
        unsafe_allow_html=True
    )

    stats = get_dashboard_stats()
    summary = stats["summary"]

    total = summary["total_tickets"] or 0
    critical = summary["critical_tickets"] or 0
    high = summary["high_priority_tickets"] or 0
    negative = summary["negative_tickets"] or 0

    # METRICS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Tickets",
        f"{total:,}"
    )

    col2.metric(
        "Critical Tickets",
        f"{critical:,}"
    )

    col3.metric(
        "High Priority",
        f"{high:,}"
    )

    col4.metric(
        "Negative Sentiment",
        f"{negative:,}"
    )

    st.divider()

    if total == 0:

        st.info(
            "No tickets have been analyzed yet. "
            "Go to Analyze Ticket to get started."
        )

    else:

        # CATEGORY AND SENTIMENT CHARTS

        left, right = st.columns(2)

        with left:

            st.subheader("Tickets by Category")

            category_df = pd.DataFrame(
                list(stats["category_counts"].items()),
                columns=["Category", "Tickets"]
            )

            fig_category = px.bar(
                category_df,
                x="Category",
                y="Tickets",
                color="Tickets",
                color_continuous_scale="Blues",
                template="plotly_dark"
            )

            fig_category.update_layout(
                showlegend=False,
                margin=dict(l=10, r=10, t=20, b=10)
            )

            st.plotly_chart(
                fig_category,
                use_container_width=True
            )

        with right:

            st.subheader("Sentiment Distribution")

            sentiment_df = pd.DataFrame(
                list(stats["sentiment_counts"].items()),
                columns=["Sentiment", "Tickets"]
            )

            fig_sentiment = px.pie(
                sentiment_df,
                names="Sentiment",
                values="Tickets",
                hole=0.55,
                template="plotly_dark"
            )

            fig_sentiment.update_layout(
                margin=dict(l=10, r=10, t=20, b=10)
            )

            st.plotly_chart(
                fig_sentiment,
                use_container_width=True
            )

        # PRIORITY DISTRIBUTION

        st.subheader("Priority Distribution")

        priority_df = pd.DataFrame(
            list(stats["priority_counts"].items()),
            columns=["Priority", "Tickets"]
        )

        priority_order = [
            "CRITICAL",
            "HIGH",
            "MEDIUM",
            "LOW"
        ]

        priority_df["Priority"] = pd.Categorical(
            priority_df["Priority"],
            categories=priority_order,
            ordered=True
        )

        priority_df = priority_df.sort_values("Priority")

        fig_priority = px.bar(
            priority_df,
            x="Priority",
            y="Tickets",
            color="Priority",
            template="plotly_dark"
        )

        fig_priority.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(
            fig_priority,
            use_container_width=True
        )

        # RECENT TICKETS

        st.divider()

        st.subheader("Recently Analyzed Tickets")

        recent_tickets = get_all_tickets(limit=5)

        if recent_tickets:

            recent_df = pd.DataFrame(recent_tickets)

            display_columns = [
                "id",
                "category",
                "sentiment",
                "priority",
                "confidence",
                "created_at"
            ]

            recent_df = recent_df[display_columns]

            recent_df["confidence"] = recent_df[
                "confidence"
            ].apply(format_percentage)

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# PAGE 2: ANALYZE TICKET
# ============================================================

elif page == "Analyze Ticket":

    st.markdown(
        '<div class="main-title">Analyze Ticket</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Classify customer requests and identify sentiment and urgency.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("ticket_analysis_form"):

        ticket_text = st.text_area(
            "Customer message",
            placeholder=(
                "Example: I have not received my refund "
                "even after several days. Please help."
            ),
            height=180
        )

        submitted = st.form_submit_button(
            "Analyze Ticket",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not ticket_text.strip():

            st.error("Please enter a customer message.")

        else:

            try:

                with st.spinner("Analyzing customer ticket..."):

                    result = analyze_ticket(ticket_text)

                    ticket_id = save_ticket(result)

                    st.session_state.analysis_result = result
                    st.session_state.last_saved_ticket_id = ticket_id

                st.success(
                    f"Ticket analyzed and saved successfully. "
                    f"Ticket ID: #{ticket_id}"
                )

            except Exception as error:

                st.error(f"Analysis failed: {error}")

    # DISPLAY ANALYSIS RESULT

    result = st.session_state.analysis_result

    if result:

        st.divider()

        st.subheader("Analysis Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown("**Predicted Category**")

            st.markdown(
                f"### {result['category']}"
            )

            st.caption(
                f"Confidence: {format_percentage(result['confidence'])}"
            )
            if result.get("is_low_confidence"):
                st.warning(
                    result.get(
                        "confidence_note",
                        "Low confidence prediction; human review recommended.",
                    )
                )

        with col2:

            st.markdown("**Customer Sentiment**")

            st.markdown(
                f"### {result['sentiment']}"
            )

            st.caption(
                f"Compound Score: "
                f"{result['sentiment_scores']['compound_score']}"
            )

        with col3:

            st.markdown("**Ticket Priority**")

            st.markdown(
                f"### {priority_color(result['priority'])} "
                f"{result['priority']}"
            )

            st.caption(result["priority_reason"])

        st.divider()

        st.subheader("Sentiment Breakdown")

        scores = result["sentiment_scores"]

        sentiment_df = pd.DataFrame({
            "Sentiment": [
                "Positive",
                "Neutral",
                "Negative"
            ],
            "Score": [
                scores["positive_score"],
                scores["neutral_score"],
                scores["negative_score"]
            ]
        })

        fig = px.bar(
            sentiment_df,
            x="Sentiment",
            y="Score",
            color="Sentiment",
            template="plotly_dark",
            range_y=[0, 1]
        )

        fig.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Original Customer Message")

        st.info(result["ticket_text"])

        st.caption(
            f"Saved Ticket ID: "
            f"#{st.session_state.last_saved_ticket_id}"
        )

        st.subheader("Suggested Reply (Local RAG)")
        suggestions = suggest_replies(
            result["ticket_text"],
            category=result["category"],
            top_k=3,
        )
        if suggestions:
            top_reply = suggestions[0]
            st.caption(
                f"Retrieved from historical {top_reply['category']} "
                f"({top_reply['intent']}) — Similarity: {top_reply['similarity']:.2f}"
            )
            st.text_area(
                "Draft Response (editable)",
                value=top_reply["suggested_reply"],
                height=160,
                key="suggested_reply_draft",
            )
            with st.expander("View Top 3 Similar Resolved Tickets"):
                for i, item in enumerate(suggestions, start=1):
                    st.markdown(
                        f"**{i}. {item['category']} ({item['intent']}) — "
                        f"Similarity: {item['similarity']:.2f}**"
                    )
                    st.caption(f"Customer query: {item['matched_question']}")
                    st.write(item["suggested_reply"])
                    if i < len(suggestions):
                        st.divider()
        else:
            st.info("No similar historical replies found for this message.")


# ============================================================
# PAGE 3: TICKET HISTORY
# ============================================================

elif page == "Ticket History":

    st.markdown(
        '<div class="main-title">Ticket History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Search, filter and inspect previously analyzed tickets.'
        '</div>',
        unsafe_allow_html=True
    )

    df = load_ticket_dataframe()

    if df.empty:

        st.info("No tickets stored yet. Analyze a ticket first.")

    else:

        # SEARCH AND FILTERS

        search_query = st.text_input(
            "Search ticket messages",
            placeholder="Search by customer message..."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            categories = sorted(
                df["category"].dropna().unique().tolist()
            )

            selected_categories = st.multiselect(
                "Category",
                categories,
                default=categories
            )

        with col2:

            priorities = [
                "CRITICAL",
                "HIGH",
                "MEDIUM",
                "LOW"
            ]

            selected_priorities = st.multiselect(
                "Priority",
                priorities,
                default=priorities
            )

        with col3:

            sentiments = sorted(
                df["sentiment"].dropna().unique().tolist()
            )

            selected_sentiments = st.multiselect(
                "Sentiment",
                sentiments,
                default=sentiments
            )

        filtered_df = df.copy()

        if search_query:

            filtered_df = filtered_df[
                filtered_df["ticket_text"].str.contains(
                    search_query,
                    case=False,
                    na=False
                )
            ]

        filtered_df = filtered_df[
            filtered_df["category"].isin(selected_categories)
            & filtered_df["priority"].isin(selected_priorities)
            & filtered_df["sentiment"].isin(selected_sentiments)
        ]

        st.caption(
            f"Showing {len(filtered_df)} of {len(df)} tickets"
        )

        display_df = filtered_df[
            [
                "id",
                "ticket_text",
                "category",
                "confidence",
                "sentiment",
                "priority",
                "created_at"
            ]
        ].copy()

        display_df["confidence"] = display_df[
            "confidence"
        ].apply(format_percentage)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # INDIVIDUAL TICKET INSPECTION

        st.divider()

        st.subheader("Inspect Ticket")

        available_ids = filtered_df["id"].tolist()

        if available_ids:

            selected_id = st.selectbox(
                "Select ticket ID",
                available_ids
            )

            selected_ticket = get_ticket_by_id(
                int(selected_id)
            )

            if selected_ticket:

                st.markdown(
                    f"**Ticket #{selected_ticket['id']}**"
                )

                st.info(selected_ticket["ticket_text"])

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Category",
                    selected_ticket["category"]
                )

                col2.metric(
                    "Sentiment",
                    selected_ticket["sentiment"]
                )

                col3.metric(
                    "Priority",
                    selected_ticket["priority"]
                )

                st.write(
                    "Confidence:",
                    format_percentage(
                        selected_ticket["confidence"]
                    )
                )

                st.write(
                    "Priority reason:",
                    selected_ticket["priority_reason"]
                )

                st.caption(
                    f"Created: {selected_ticket['created_at']}"
                )

                if st.button(
                    "Delete This Ticket",
                    type="secondary"
                ):

                    deleted = delete_ticket(
                        int(selected_id)
                    )

                    if deleted:
                        st.success("Ticket deleted.")
                        st.rerun()
                    else:
                        st.error("Ticket could not be deleted.")

        else:

            st.warning("No tickets match the selected filters.")


# ============================================================
# PAGE 4: ABOUT
# ============================================================

elif page == "About":

    st.markdown(
        '<div class="main-title">About Rizzolve</div>',
        unsafe_allow_html=True
    )

    

    st.subheader("Project Overview")

    st.write("""
    Rizzolve is a customer support ticket analysis platform
    designed to automate ticket categorization, sentiment
    identification and priority detection.

    It combines a locally trained machine learning classifier
    with sentiment analysis and rule-based business logic.
    """)

    st.subheader("Technology Stack")

    technologies = {
        "Programming Language": "Python",
        "Frontend": "Streamlit",
        "Machine Learning": "Scikit-learn",
        "Text Vectorization": "TF-IDF",
        "Classification Algorithm": "Logistic Regression",
        "Sentiment Analysis": "VADER",
        "Database": "SQLite",
        "Data Processing": "Pandas",
        "Visualization": "Plotly",
        "Model Persistence": "Joblib"
    }

    tech_df = pd.DataFrame(
        list(technologies.items()),
        columns=["Component", "Technology"]
    )

    st.table(tech_df)

    st.subheader("ML Model")

    metrics_path = ROOT_DIR / "models" / "evaluation_metrics.json"

    if metrics_path.exists():

        import json

        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            format_percentage(metrics["accuracy"])
        )

        col2.metric(
            "Macro F1",
            format_percentage(metrics["macro_f1"])
        )

        col3.metric(
            "Weighted F1",
            format_percentage(metrics["weighted_f1"])
        )

        st.caption(
            "Evaluation on a held-out test split of the "
            "Bitext synthetic customer support dataset. "
            "These results do not establish real-world performance."
        )

    



