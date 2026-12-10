"""
Customer Sentiment Analysis Dashboard - Project 1
AI-Powered Customer Feedback Intelligence Platform
Built with scikit-learn (LinearSVC + TF-IDF), Streamlit, Pandas, and Plotly.
Structured with high-end top segmented navigation tabs and mission control sidebar.
"""

import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils

# ---------------------------------------------------------------------------
# Streamlit Page Configuration & Global Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Sentiment Intelligence Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS (Includes high-contrast theme and modern tab styling)
st.markdown(utils.get_custom_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model Loader with Error Guard
# ---------------------------------------------------------------------------
try:
    model = utils.load_sentiment_model("sentiment_model.pkl")
    model_loaded = True
except Exception as err:
    model_loaded = False
    model_error_msg = str(err)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    if model_loaded:
        st.session_state.history = utils.get_seed_reviews_for_dashboard(model)
    else:
        st.session_state.history = []

if "last_analyzed_hash" not in st.session_state:
    st.session_state.last_analyzed_hash = None

if "single_review_text" not in st.session_state:
    st.session_state.single_review_text = ""

if "batch_annotated_df" not in st.session_state:
    st.session_state.batch_annotated_df = None

if "batch_stats" not in st.session_state:
    st.session_state.batch_stats = None


# ---------------------------------------------------------------------------
# Reusable Plotly Chart Helpers (High-Contrast Theme)
# ---------------------------------------------------------------------------
def build_sentiment_bar_chart(stats: Dict[str, Any]) -> go.Figure:
    """Create an elegant vertical bar chart of sentiment counts."""
    categories = ["Positive", "Neutral", "Negative"]
    counts = [
        stats.get("positive_count", 0),
        stats.get("neutral_count", 0),
        stats.get("negative_count", 0),
    ]
    colors = [
        utils.SENTIMENT_CONFIG["Positive"]["color"],
        utils.SENTIMENT_CONFIG["Neutral"]["color"],
        utils.SENTIMENT_CONFIG["Negative"]["color"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=counts,
                marker=dict(color=colors, line=dict(color="rgba(0,0,0,0.15)", width=1.5)),
                text=[f"<b>{c}</b>" for c in counts],
                textposition="outside",
                textfont=dict(size=14, color="#0F172A", family="Plus Jakarta Sans"),
                hovertemplate="<b>%{x} Sentiment</b>: %{y} reviews<extra></extra>",
                width=0.45,
            )
        ]
    )
    fig.update_layout(
        title=dict(text="<b>Sentiment Volume Distribution</b>", font=dict(size=16, color="#0F172A")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=20, r=20, t=50, b=20),
        height=320,
        font=dict(color="#0F172A", family="Plus Jakarta Sans"),
        xaxis=dict(
            title="",
            tickfont=dict(size=13, color="#0F172A", family="Plus Jakarta Sans", weight=700),
            showgrid=False,
            linecolor="#CBD5E1",
        ),
        yaxis=dict(
            title="Number of Reviews",
            title_font=dict(color="#334155", size=12),
            tickfont=dict(size=11, color="#475569"),
            gridcolor="#F1F5F9",
            zeroline=False,
            linecolor="#CBD5E1",
        ),
    )
    return fig


def build_sentiment_donut_chart(stats: Dict[str, Any]) -> go.Figure:
    """Create a modern donut chart for sentiment share."""
    categories = ["Positive", "Neutral", "Negative"]
    counts = [
        stats.get("positive_count", 0),
        stats.get("neutral_count", 0),
        stats.get("negative_count", 0),
    ]
    colors = [
        utils.SENTIMENT_CONFIG["Positive"]["color"],
        utils.SENTIMENT_CONFIG["Neutral"]["color"],
        utils.SENTIMENT_CONFIG["Negative"]["color"],
    ]

    total = sum(counts)
    if total == 0:
        counts = [1, 1, 1]
        colors = ["#E2E8F0", "#E2E8F0", "#E2E8F0"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=categories,
                values=counts,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
                textinfo="percent+label" if total > 0 else "none",
                hoverinfo="label+value+percent" if total > 0 else "none",
                textfont=dict(size=12, family="Plus Jakarta Sans", color="#0F172A"),
            )
        ]
    )
    fig.update_layout(
        title=dict(text="<b>Sentiment Percentage Share</b>", font=dict(size=16, color="#0F172A")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        height=320,
        font=dict(color="#0F172A", family="Plus Jakarta Sans"),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color="#0F172A"),
        ),
        annotations=[
            dict(
                text=f"<b>{total}</b><br><span style='font-size:11px;color:#475569;'>Reviews</span>",
                x=0.5,
                y=0.5,
                font=dict(size=20, color="#0F172A", family="Plus Jakarta Sans", weight=800),
                showarrow=False,
            )
        ]
        if total > 0
        else [],
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Mission Control & System Telemetry Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    # 1. Brand Header
    st.markdown(
        """
        <div style="padding: 0.25rem 0 1rem 0;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 2.2rem;">⚡</span>
                <div>
                    <h2 style="font-size: 1.25rem; font-weight: 800; margin: 0; color: #0F172A !important; letter-spacing: -0.02em;">SentimentAI Pro</h2>
                    <span style="font-size: 0.74rem; color: #1E40AF !important; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">Customer Feedback Studio</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Live Session Feed Telemetry Card
    active_history_count = len(st.session_state.history)
    history_sentiments = [item["sentiment"] for item in st.session_state.history]
    sidebar_stats = utils.calculate_summary_stats(history_sentiments)

    st.markdown(
        f"""
        <div style="background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: #475569 !important; letter-spacing: 0.05em;">Session Feedback Feed</span>
                <span style="font-size: 0.7rem; font-weight: 700; background: #DCFCE7; color: #166534; padding: 0.15rem 0.5rem; border-radius: 9999px;">Active</span>
            </div>
            <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A !important; margin: 0.35rem 0 0.2rem 0;">
                {active_history_count} <span style="font-size: 0.85rem; font-weight: 600; color: #64748B !important;">records</span>
            </div>
            <div style="font-size: 0.75rem; color: #065F46 !important; font-weight: 700; display: flex; align-items: center; gap: 6px;">
                <span>●</span> Pipeline Active & Healthy
            </div>
            <div style="margin-top: 0.6rem; padding-top: 0.6rem; border-top: 1px solid #E2E8F0; font-size: 0.74rem; color: #475569 !important; display: flex; justify-content: space-between;">
                <span>Net Sentiment: <strong style="color: #0F172A !important;">{sidebar_stats['net_sentiment_score']:+0.1f}</strong></span>
                <span>CSAT: <strong style="color: #0F172A !important;">{sidebar_stats['csat_index']:.0f}%</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Control Actions
    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("🔄 Reset Feed", use_container_width=True, help="Reload initial sample reviews"):
            if model_loaded:
                st.session_state.history = utils.get_seed_reviews_for_dashboard(model)
                st.session_state.last_analyzed_hash = None
                st.rerun()

    with col_sb2:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear session history"):
            st.session_state.history = []
            st.session_state.last_analyzed_hash = None
            st.rerun()

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 3. Model Architecture Card
    st.markdown(
        """
        <div style="background: #FFFFFF; border: 1.5px solid #E2E8F0; border-radius: 12px; padding: 0.9rem; margin-bottom: 1rem;">
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: #475569 !important; letter-spacing: 0.05em; margin-bottom: 0.4rem;">Model Architecture</div>
            <div style="font-size: 0.85rem; font-weight: 700; color: #0F172A !important;">LinearSVC + TF-IDF</div>
            <div style="font-size: 0.74rem; color: #64748B !important; margin-top: 0.15rem;">50k n-grams • Sublinear TF</div>
            <div style="margin-top: 0.5rem; display: flex; gap: 8px;">
                <span style="background: #EFF6FF; color: #1E40AF; padding: 0.2rem 0.5rem; border-radius: 6px; font-size: 0.72rem; font-weight: 700;">Accuracy: 82.4%</span>
                <span style="background: #F1F5F9; color: #334155; padding: 0.2rem 0.5rem; border-radius: 6px; font-size: 0.72rem; font-weight: 600;">Test N=4,529</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Project Blueprint Card
    st.markdown(
        """
        <div style="background: #FFFFFF; border: 1.5px solid #E2E8F0; border-radius: 12px; padding: 0.9rem;">
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: #475569 !important; letter-spacing: 0.05em; margin-bottom: 0.35rem;">Project Overview</div>
            <div style="font-size: 0.82rem; font-weight: 700; color: #0F172A !important;">Project 1: Customer Sentiment Analysis</div>
            <div style="font-size: 0.74rem; color: #64748B !important; margin-top: 0.2rem; line-height: 1.4;">
                Kaggle E-Commerce Dataset<br/>
                Notebook: <code>Vaidsys(Project_1).ipynb</code><br/>
                Offline Scikit-Learn Inference
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Guard: Check Model Status
# ---------------------------------------------------------------------------
if not model_loaded:
    st.error(
        f"🚨 **Model Initialization Error:** Could not load `sentiment_model.pkl`.\n\n"
        f"Error details: `{model_error_msg}`\n\n"
        "Please ensure `sentiment_model.pkl` is located in the application directory."
    )
    st.stop()


# ===========================================================================
# TOP HIGH-END SEGMENTED TABS (Transforming options into modern tabs)
# ===========================================================================
tab_overview, tab_classifier, tab_trends, tab_batch, tab_model, tab_blueprint = st.tabs([
    "📊 Executive Overview & KPIs",
    "⚡ Real-Time Classifier & Explainable AI",
    "📈 Sentiment Trends & Insights",
    "📁 Enterprise Batch CSV Analysis",
    "🔬 NLP Model Lab & Notebook Explorer",
    "📋 Project Blueprint & Scope",
])


# ===========================================================================
# TAB 1: EXECUTIVE OVERVIEW & LIVE KPIS
# ===========================================================================
with tab_overview:
    st.markdown(
        """
        <div class="exec-header">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px;">
                <div>
                    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 0.35rem;">
                        <span class="exec-tag">NLP Production Pipeline</span>
                        <span class="exec-tag" style="background: rgba(16, 185, 129, 0.25) !important; border-color: #10B981 !important; color: #FFFFFF !important;">Live System</span>
                    </div>
                    <h1 class="exec-title">Customer Sentiment Intelligence Dashboard</h1>
                    <p class="exec-subtitle">
                        Automated AI classification and real-time monitoring of customer feedback to elevate customer experience (CX).
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = utils.calculate_summary_stats(history_sentiments)
    total_reviews = stats["total"]

    # Top KPI Row
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    with kpi1:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #1E3A8A !important;">
                <div class="metric-label">Total Feedback</div>
                <div class="metric-value">{total_reviews}</div>
                <div class="metric-subtext">Processed reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi2:
        nss = stats["net_sentiment_score"]
        nss_color = "#10B981" if nss >= 30 else ("#D97706" if nss >= 0 else "#EF4444")
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid {nss_color} !important;">
                <div class="metric-label">Net Sentiment (NSS)</div>
                <div class="metric-value" style="color: {nss_color} !important;">{nss:+0.1f}</div>
                <div class="metric-subtext">% Positive minus % Negative</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi3:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #10B981 !important;">
                <div class="metric-label" style="color: #065F46 !important;">Positive Feedback</div>
                <div class="metric-value" style="color: #065F46 !important;">{stats['positive_count']}</div>
                <div class="metric-subtext">{stats['positive_pct']}% of total volume</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #D97706 !important;">
                <div class="metric-label" style="color: #92400E !important;">Neutral Feedback</div>
                <div class="metric-value" style="color: #92400E !important;">{stats['neutral_count']}</div>
                <div class="metric-subtext">{stats['neutral_pct']}% of total volume</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi5:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #EF4444 !important;">
                <div class="metric-label" style="color: #991B1B !important;">Negative Feedback</div>
                <div class="metric-value" style="color: #991B1B !important;">{stats['negative_count']}</div>
                <div class="metric-subtext">{stats['negative_pct']}% of total volume</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    if total_reviews == 0:
        with st.container(border=True):
            st.markdown(
                """
                <div style="text-align: center; padding: 2rem 1rem;">
                    <div style="font-size: 2.8rem; margin-bottom: 0.75rem;">📋</div>
                    <h3 style="font-size: 1.3rem; font-weight: 800; color: #0F172A !important; margin-bottom: 0.5rem;">No Reviews in Active Session</h3>
                    <p style="font-size: 0.95rem; color: #475569 !important; max-width: 550px; margin: 0 auto 1.5rem auto;">
                        This dashboard computes all metrics and visual analytics directly from real-time customer predictions.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_a, c_b = st.columns(2)
            with c_a:
                st.info("💡 **Single Review Analysis:** Switch to **⚡ Real-Time Classifier** above.")
            with c_b:
                st.info("📁 **Batch File Processing:** Switch to **📁 Enterprise Batch Analysis** above.")

    else:
        # Chart Section: Volume & Share in native clean containers
        row_c1, row_c2 = st.columns([1, 1])

        with row_c1:
            with st.container(border=True):
                st.plotly_chart(build_sentiment_bar_chart(stats), use_container_width=True)

        with row_c2:
            with st.container(border=True):
                st.plotly_chart(build_sentiment_donut_chart(stats), use_container_width=True)

        # Department Sentiment Matrix
        has_departments = any("department" in item for item in st.session_state.history)
        if has_departments:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                        <h3 style="font-size: 1.15rem; font-weight: 800; color: #0F172A !important; margin: 0;">Department Sentiment Breakdown</h3>
                        <span style="font-size: 0.8rem; color: #475569 !important; font-weight: 600;">Cross-category customer sentiment distribution</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                hist_df = pd.DataFrame(st.session_state.history)
                dept_df = hist_df.groupby(["department", "sentiment"]).size().unstack(fill_value=0)

                for col_name in ["Positive", "Neutral", "Negative"]:
                    if col_name not in dept_df.columns:
                        dept_df[col_name] = 0

                dept_df = dept_df[["Positive", "Neutral", "Negative"]]
                dept_df["Total"] = dept_df.sum(axis=1)
                dept_df["Net Sentiment Score"] = (
                    (dept_df["Positive"] - dept_df["Negative"]) / dept_df["Total"] * 100
                ).round(1)

                fig_dept = px.bar(
                    dept_df.reset_index(),
                    x="department",
                    y=["Positive", "Neutral", "Negative"],
                    barmode="group",
                    color_discrete_map={
                        "Positive": utils.SENTIMENT_CONFIG["Positive"]["color"],
                        "Neutral": utils.SENTIMENT_CONFIG["Neutral"]["color"],
                        "Negative": utils.SENTIMENT_CONFIG["Negative"]["color"],
                    },
                    labels={"department": "Store Department", "value": "Review Volume", "variable": "Sentiment"},
                    height=300,
                )
                fig_dept.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#FFFFFF",
                    font=dict(color="#0F172A", family="Plus Jakarta Sans"),
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        font=dict(color="#0F172A", size=12),
                    ),
                    xaxis=dict(tickfont=dict(color="#0F172A", size=12, weight=700), linecolor="#CBD5E1"),
                    yaxis=dict(gridcolor="#F1F5F9", tickfont=dict(color="#475569", size=11), linecolor="#CBD5E1"),
                )
                st.plotly_chart(fig_dept, use_container_width=True)

        # Live Feed of Recent Feedback Table
        st.markdown(
            """
            <div style="margin-top: 1.5rem; margin-bottom: 0.75rem; display: flex; justify-content: space-between; align-items: center;">
                <h3 style="font-size: 1.2rem; font-weight: 800; color: #0F172A !important; margin: 0;">Live Customer Feedback Feed</h3>
                <span style="font-size: 0.8rem; color: #475569 !important; font-weight: 600;">Latest classified interactions (Newest first)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        feed_df = pd.DataFrame(reversed(st.session_state.history))
        display_cols = ["timestamp", "sentiment", "review"]
        if "department" in feed_df.columns:
            display_cols.insert(1, "department")
        if "rating" in feed_df.columns:
            display_cols.insert(2, "rating")

        sub_feed = feed_df[[c for c in display_cols if c in feed_df.columns]].copy()
        sub_feed.columns = [c.replace("_", " ").title() for c in sub_feed.columns]

        with st.container(border=True):
            st.dataframe(sub_feed, use_container_width=True, hide_index=True)

        # Export session history
        export_bytes = feed_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Classified Feedback as CSV",
            data=export_bytes,
            file_name=f"customer_feedback_feed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 2: REAL-TIME CLASSIFIER & EXPLAINABLE AI
# ===========================================================================
with tab_classifier:
    st.markdown(
        """
        <div class="exec-header">
            <span class="exec-tag">NLP Task 3: Real-Time Classification</span>
            <h1 class="exec-title">Real-Time Review Classifier & Explainable AI</h1>
            <p class="exec-subtitle">
                Inspect raw decision hyperplane margins, detect key sentiment drivers via TF-IDF weights, and receive instant customer care action items.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<p style='font-size: 0.85rem; font-weight: 700; color: #0F172A !important; margin-bottom: 0.4rem;'>Quick Interactive Samples:</p>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)

    with s1:
        if st.button("✨ Notebook Positive #1", use_container_width=True):
            st.session_state.single_review_text = "I absolutely love this dress. The quality is excellent!"
            st.rerun()

    with s2:
        if st.button("⚖️ Notebook Neutral #2", use_container_width=True):
            st.session_state.single_review_text = "The product is okay, nothing special."
            st.rerun()

    with s3:
        if st.button("⚠️ Notebook Negative #3", use_container_width=True):
            st.session_state.single_review_text = "Terrible quality. The fabric tore after one wash."
            st.rerun()

    with s4:
        if st.button("⚠️ Notebook Negative #4", use_container_width=True):
            st.session_state.single_review_text = "The color is nice, but the fitting is disappointing."
            st.rerun()

    with st.form("sentiment_classification_form"):
        user_text = st.text_area(
            "Enter customer feedback or review comment:",
            value=st.session_state.single_review_text,
            height=130,
            placeholder="Type or paste customer feedback here (e.g. 'The material is luxurious and fits like a glove!')...",
        )

        c_submit, c_reset = st.columns([4, 1])
        with c_submit:
            submit_btn = st.form_submit_button("🔍 Classify Sentiment & Explain AI", type="primary", use_container_width=True)
        with c_reset:
            reset_btn = st.form_submit_button("🔄 Clear", use_container_width=True)

    if reset_btn:
        st.session_state.single_review_text = ""
        st.rerun()

    if submit_btn:
        is_valid, validation_msg = utils.validate_review_input(user_text)

        if not is_valid:
            st.warning(f"⚠️ {validation_msg}")
        else:
            with st.spinner("Executing NLP pipeline inference and feature explanation..."):
                try:
                    exp = utils.explain_prediction(model, validation_msg)
                    prediction = exp["sentiment"]
                    cfg = utils.SENTIMENT_CONFIG[prediction]

                    fingerprint = f"{exp['clean_text']}::{prediction}"
                    if st.session_state.last_analyzed_hash != fingerprint:
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        st.session_state.history.append({
                            "review": exp["clean_text"],
                            "sentiment": prediction,
                            "timestamp": timestamp,
                            "department": "Custom Input",
                            "rating": 5 if prediction == "Positive" else (3 if prediction == "Neutral" else 1),
                            "id": f"LIVE-{len(st.session_state.history)+1}",
                        })
                        st.session_state.last_analyzed_hash = fingerprint

                    st.markdown(
                        f"""
                        <div style="background-color: {cfg['bg_color']}; border: 2.5px solid {cfg['border_color']}; border-radius: 14px; padding: 1.5rem; margin-top: 1.5rem;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                <span style="font-size: 0.8rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.08em; color: {cfg['text_color']} !important;">
                                    AI Classification Result
                                </span>
                                <span class="badge-{prediction.lower()}">
                                    {cfg['icon']} {prediction}
                                </span>
                            </div>
                            <div style="font-size: 2.2rem; font-weight: 800; color: {cfg['text_color']} !important; margin-bottom: 0.25rem;">
                                {prediction} Customer Sentiment
                            </div>
                            <div style="font-size: 0.92rem; color: #334155 !important; font-weight: 600; margin-bottom: 1rem;">
                                Strategic Pipeline Action: <strong style="color: #0F172A !important;">{cfg['action_tag']}</strong>
                            </div>
                            <div class="result-box-inner">
                                <span style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #475569 !important;">Analyzed Review Text:</span>
                                <p style="font-size: 1rem; color: #0F172A !important; margin: 0.35rem 0 0 0; line-height: 1.6; font-style: italic;">
                                    "{exp['clean_text']}"
                                </p>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("<h3 style='color: #0F172A !important; font-weight: 800; margin-top: 1.5rem;'>Explainable AI & Decision Geometry</h3>", unsafe_allow_html=True)
                    e_col1, e_col2 = st.columns([1, 1])

                    with e_col1:
                        with st.container(border=True):
                            st.markdown("<h4 style='color: #0F172A !important; margin-top: 0;'>LinearSVC Decision Boundary Margins</h4>", unsafe_allow_html=True)
                            st.caption("Raw signed distance from separating hyperplane (w · x + b). The class with maximum margin determines the prediction.")

                            margin_df = pd.DataFrame([
                                {"Class": cls, "Margin Distance": val}
                                for cls, val in exp["margins"].items()
                            ])

                            fig_margin = go.Figure(
                                go.Bar(
                                    x=margin_df["Margin Distance"],
                                    y=margin_df["Class"],
                                    orientation="h",
                                    marker=dict(
                                        color=[utils.SENTIMENT_CONFIG[cls]["color"] for cls in margin_df["Class"]],
                                        line=dict(color="rgba(0,0,0,0.15)", width=1.5),
                                    ),
                                    text=[f"<b>{v:+0.2f}</b>" for v in margin_df["Margin Distance"]],
                                    textposition="auto",
                                    textfont=dict(size=13, color="#FFFFFF", family="Plus Jakarta Sans", weight=700),
                                )
                            )
                            fig_margin.update_layout(
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="#FFFFFF",
                                font=dict(color="#0F172A", family="Plus Jakarta Sans"),
                                margin=dict(l=10, r=20, t=10, b=10),
                                height=200,
                                xaxis=dict(gridcolor="#F1F5F9", tickfont=dict(color="#475569", size=11), linecolor="#CBD5E1"),
                                yaxis=dict(autorange="reversed", tickfont=dict(color="#0F172A", size=13, weight=700), linecolor="#CBD5E1"),
                            )
                            st.plotly_chart(fig_margin, use_container_width=True)

                    with e_col2:
                        with st.container(border=True):
                            st.markdown("<h4 style='color: #0F172A !important; margin-top: 0;'>Top Contributing TF-IDF Terms</h4>", unsafe_allow_html=True)
                            st.caption("Key words or n-grams from the review with the strongest positive weights toward this classification.")

                            if exp["top_drivers"]:
                                chip_html = "".join([
                                    f"<span class='word-chip word-chip-{prediction.lower()[:3]}'>{term}</span>"
                                    for term in exp["top_drivers"]
                                ])
                                st.markdown(f"<div style='margin-top: 0.5rem;'>{chip_html}</div>", unsafe_allow_html=True)
                            else:
                                st.info("General vocabulary match (no single term dominated the sparse vector).")

                            if exp["top_drags"]:
                                st.markdown("<p style='font-size: 0.8rem; font-weight: 700; color: #475569 !important; margin-top: 1rem; margin-bottom: 0.25rem;'>Opposing Signals:</p>", unsafe_allow_html=True)
                                drag_html = "".join([
                                    f"<span class='word-chip'>{term}</span>"
                                    for term in exp["top_drags"]
                                ])
                                st.markdown(f"<div>{drag_html}</div>", unsafe_allow_html=True)

                    rec = exp["recommendation"]
                    with st.container(border=True):
                        st.markdown(
                            f"""
                            <div style="border-left: 5px solid #2563EB; padding-left: 1rem;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                    <h4 style="color: #0F172A !important; margin: 0; font-weight: 800;">Actionable Customer Care Recommendation</h4>
                                    <span style="font-size: 0.75rem; font-weight: 700; padding: 0.25rem 0.6rem; border-radius: 6px; background: #DBEAFE; color: #1E40AF !important;">
                                        {rec['urgency']}
                                    </span>
                                </div>
                                <div style="font-size: 0.88rem; color: #334155 !important; margin-bottom: 0.75rem;">
                                    <strong style="color: #0F172A !important;">Department Category:</strong> {rec['category']}
                                </div>
                                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.85rem; margin-bottom: 0.5rem;">
                                    <strong style="color: #0F172A !important;">Recommended Internal Action:</strong><br/>
                                    <span style="color: #334155 !important; font-size: 0.92rem;">{rec['action']}</span>
                                </div>
                                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.85rem;">
                                    <strong style="color: #0F172A !important;">Customer Recovery Protocol:</strong><br/>
                                    <span style="color: #334155 !important; font-size: 0.92rem;">{rec['response']}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                except Exception as e:
                    st.error(f"Inference error: {str(e)}")


# ===========================================================================
# TAB 3: SENTIMENT TRENDS & ACTIONABLE INSIGHTS
# ===========================================================================
with tab_trends:
    st.markdown(
        """
        <div class="exec-header">
            <span class="exec-tag">Objective 3 & Goal 2: Trend Analytics</span>
            <h1 class="exec-title">Sentiment Trends & Actionable Insights</h1>
            <p class="exec-subtitle">
                Monitor sentiment trajectories over time, identify emerging customer pain points, and explore automated recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(st.session_state.history) < 3:
        st.info("💡 Analyze at least 3 reviews or click 'Reset Feed' in the sidebar to visualize sentiment trends over time.")
    else:
        trend_df = pd.DataFrame(st.session_state.history)
        trend_df["datetime"] = pd.to_datetime(trend_df["timestamp"], errors="coerce")
        trend_df = trend_df.dropna(subset=["datetime"]).sort_values("datetime")

        trend_df["date"] = trend_df["datetime"].dt.date
        daily_counts = trend_df.groupby(["date", "sentiment"]).size().unstack(fill_value=0)

        for col in ["Positive", "Neutral", "Negative"]:
            if col not in daily_counts.columns:
                daily_counts[col] = 0

        with st.container(border=True):
            st.markdown("<h3 style='color: #0F172A !important; font-weight: 800; margin-top: 0;'>Sentiment Volume Timeline</h3>", unsafe_allow_html=True)
            st.caption("Daily tracking of classified customer sentiment volume across all touchpoints.")

            fig_trend = go.Figure()

            for sentiment_label in ["Positive", "Neutral", "Negative"]:
                fig_trend.add_trace(
                    go.Scatter(
                        x=daily_counts.index,
                        y=daily_counts[sentiment_label],
                        mode="lines+markers",
                        name=sentiment_label,
                        line=dict(
                            color=utils.SENTIMENT_CONFIG[sentiment_label]["color"],
                            width=3,
                            shape="spline",
                        ),
                        marker=dict(size=8),
                        hovertemplate="<b>%{x}</b><br>" + f"{sentiment_label}: %{{y}} reviews<extra></extra>",
                    )
                )

            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#0F172A", family="Plus Jakarta Sans"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=340,
                xaxis=dict(title="", tickfont=dict(size=12, color="#0F172A", weight=600), gridcolor="#F1F5F9", linecolor="#CBD5E1"),
                yaxis=dict(title="Review Count", title_font=dict(color="#334155", size=12), tickfont=dict(size=11, color="#475569"), gridcolor="#F1F5F9", linecolor="#CBD5E1"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#0F172A")),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        st.markdown("<h3 style='color: #0F172A !important; font-weight: 800; margin-top: 1.5rem;'>Root Cause Drivers & Action Matrix</h3>", unsafe_allow_html=True)
        c_praise, c_pain = st.columns(2)

        with c_praise:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="border-top: 4px solid #10B981; padding-top: 0.5rem;">
                        <h4 style="color: #065F46 !important; margin-top: 0; font-weight: 800;">Top Customer Delight Drivers</h4>
                        <p style="font-size: 0.88rem; color: #475569 !important;">Core themes correlated with 5-star ratings and positive sentiment:</p>
                        <ul style="font-size: 0.92rem; color: #0F172A !important; line-height: 1.8; padding-left: 1.25rem;">
                            <li><strong>Fit & Silhouette:</strong> "Flattering", "fits like a glove", "true to size".</li>
                            <li><strong>Fabric Quality:</strong> "Soft material", "silky", "breathable", "high quality".</li>
                            <li><strong>Style & Compliments:</strong> "Super chic", "many compliments", "gorgeous lace".</li>
                        </ul>
                        <div style="background: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 8px; padding: 0.75rem; font-size: 0.85rem; color: #065F46 !important; font-weight: 600;">
                            <strong>Strategic Action:</strong> Feature customer testimonials in marketing campaigns and expand inventory for top-rated silhouettes.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with c_pain:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="border-top: 4px solid #EF4444; padding-top: 0.5rem;">
                        <h4 style="color: #991B1B !important; margin-top: 0; font-weight: 800;">Emerging Customer Pain Points</h4>
                        <p style="font-size: 0.88rem; color: #475569 !important;">Root causes associated with negative reviews requiring immediate intervention:</p>
                        <ul style="font-size: 0.92rem; color: #0F172A !important; line-height: 1.8; padding-left: 1.25rem;">
                            <li><strong>Fabric Durability:</strong> "Tore after one wash", "cheap polyester", "loose buttons".</li>
                            <li><strong>Sizing Inconsistency:</strong> "Runs very large", "tight in chest", "unflattering cut".</li>
                            <li><strong>Sheerness:</strong> "Fabric is too thin/sheer", "requires undershirt".</li>
                        </ul>
                        <div style="background: #FEF2F2; border: 1px solid #FECACA; border-radius: 8px; padding: 0.75rem; font-size: 0.85rem; color: #991B1B !important; font-weight: 600;">
                            <strong>Strategic Action:</strong> Audit garment wash test protocols with suppliers and update sizing advice on affected product pages.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ===========================================================================
# TAB 4: ENTERPRISE BATCH CSV ANALYSIS
# ===========================================================================
with tab_batch:
    st.markdown(
        """
        <div class="exec-header">
            <span class="exec-tag">NLP Task 1 & 3: Batch Processing</span>
            <h1 class="exec-title">Enterprise Batch CSV Feedback Analysis</h1>
            <p class="exec-subtitle">
                High-throughput offline batch processing. Upload customer feedback datasets to classify sentiment, evaluate Net Sentiment Score, and export annotated data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_feedback_path = "ecommerce_sample_feedback.csv"
    has_sample = os.path.exists(sample_feedback_path)

    top_b1, top_b2 = st.columns([3, 1])

    with top_b1:
        uploaded_csv = st.file_uploader(
            "Upload Customer Feedback CSV",
            type=["csv"],
            help="Upload a CSV file containing at least one review text column.",
        )

    with top_b2:
        st.markdown("<p style='font-size: 0.85rem; font-weight: 700; color: #0F172A !important; margin-top: 0.5rem;'>Included Sample:</p>", unsafe_allow_html=True)
        load_sample_btn = st.button("📂 Load E-Commerce Dataset", use_container_width=True, help="Load 30 realistic feedback records")

        if has_sample:
            with open(sample_feedback_path, "rb") as f:
                s_bytes = f.read()
            st.download_button(
                label="📥 Download Template",
                data=s_bytes,
                file_name="ecommerce_reviews_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

    active_df = None
    data_label = ""

    if load_sample_btn and has_sample:
        active_df = pd.read_csv(sample_feedback_path)
        data_label = "ecommerce_sample_feedback.csv (30 E-Commerce Reviews)"
        st.info(f"Loaded bundled dataset: **{data_label}**")

    elif uploaded_csv is not None:
        try:
            try:
                active_df = pd.read_csv(uploaded_csv)
            except UnicodeDecodeError:
                uploaded_csv.seek(0)
                active_df = pd.read_csv(uploaded_csv, encoding="latin1")
            data_label = uploaded_csv.name
        except Exception as e:
            st.error(f"Could not parse uploaded CSV: {str(e)}")

    if active_df is not None:
        if active_df.empty:
            st.warning("⚠️ The uploaded CSV file has no data rows.")
        else:
            with st.container(border=True):
                st.markdown(f"<h4 style='color: #0F172A !important; margin-top: 0;'>Data Preview: {data_label}</h4>", unsafe_allow_html=True)
                st.dataframe(active_df.head(4), use_container_width=True, hide_index=True)
                st.caption(f"Total Rows: {len(active_df)} | Total Columns: {len(active_df.columns)}")

            candidate_text_cols = [
                c for c in active_df.columns
                if any(kw in c.lower() for kw in ["review", "text", "comment", "feedback", "body", "content"])
            ]
            default_text_idx = active_df.columns.get_loc(candidate_text_cols[0]) if candidate_text_cols else 0

            candidate_cat_cols = [
                c for c in active_df.columns
                if any(kw in c.lower() for kw in ["department", "category", "class", "division"])
            ]

            b_c1, b_c2, b_c3 = st.columns([2, 2, 1])

            with b_c1:
                selected_text_col = st.selectbox(
                    "Review Text Column (Required):",
                    options=list(active_df.columns),
                    index=default_text_idx,
                )

            with b_c2:
                cat_options = ["None"] + list(active_df.columns)
                default_cat_idx = (
                    cat_options.index(candidate_cat_cols[0]) if candidate_cat_cols else 0
                )
                selected_cat_col = st.selectbox(
                    "Department / Category Column (Optional):",
                    options=cat_options,
                    index=default_cat_idx,
                )
                chosen_cat = None if selected_cat_col == "None" else selected_cat_col

            with b_c3:
                sync_feed = st.checkbox(
                    "Sync with Feed",
                    value=True,
                    help="Add batch results to the Live Dashboard Feed",
                )

            if st.button("🚀 Execute High-Throughput Batch Classification", type="primary", use_container_width=True):
                with st.spinner("Classifying entire dataset through LinearSVC pipeline..."):
                    try:
                        annotated_df, batch_stats = utils.process_uploaded_csv(
                            model, active_df, selected_text_col, category_column=chosen_cat
                        )
                        st.session_state.batch_annotated_df = annotated_df
                        st.session_state.batch_stats = batch_stats

                        if sync_feed:
                            valid_rows = annotated_df[
                                annotated_df["Predicted Sentiment"].isin(["Positive", "Neutral", "Negative"])
                            ]
                            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            for _, r in valid_rows.iterrows():
                                st.session_state.history.append({
                                    "review": str(r[selected_text_col]).strip(),
                                    "sentiment": r["Predicted Sentiment"],
                                    "timestamp": str(r.get("Timestamp", now_str)),
                                    "department": str(r.get(chosen_cat, "General")) if chosen_cat else "General",
                                    "rating": int(r.get("Rating", 3)) if "Rating" in r else 3,
                                    "id": str(r.get("Feedback_ID", f"BATCH-{len(st.session_state.history)+1}")),
                                })

                        st.success(f"✅ Successfully processed {batch_stats['analyzed_rows']} reviews!")
                    except Exception as err:
                        st.error(f"Batch processing error: {str(err)}")

    if st.session_state.batch_annotated_df is not None and st.session_state.batch_stats is not None:
        b_df = st.session_state.batch_annotated_df
        b_stats = st.session_state.batch_stats

        st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'/>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0F172A !important; font-weight: 800;'>Batch Classification Output</h3>", unsafe_allow_html=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.metric("Total Analyzed", b_stats["analyzed_rows"], f"{b_stats['blank_rows']} skipped")
        with k2:
            st.metric("Net Sentiment Score", f"{b_stats['net_sentiment_score']:+0.1f}")
        with k3:
            st.metric("Positive", b_stats["positive_count"], f"{b_stats['positive_pct']}%")
        with k4:
            st.metric("Neutral", b_stats["neutral_count"], f"{b_stats['neutral_pct']}%")
        with k5:
            st.metric("Negative", b_stats["negative_count"], f"{b_stats['negative_pct']}%")

        bv1, bv2 = st.columns(2)
        with bv1:
            with st.container(border=True):
                st.plotly_chart(build_sentiment_bar_chart(b_stats), use_container_width=True)

        with bv2:
            with st.container(border=True):
                st.plotly_chart(build_sentiment_donut_chart(b_stats), use_container_width=True)

        st.markdown("<h4 style='color: #0F172A !important; font-weight: 800;'>Annotated Dataset</h4>", unsafe_allow_html=True)
        with st.container(border=True):
            st.dataframe(b_df, use_container_width=True)

        annotated_csv_bytes = b_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="💾 Download Annotated CSV File",
            data=annotated_csv_bytes,
            file_name=f"sentiment_annotated_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary",
        )


# ===========================================================================
# TAB 5: NLP MODEL LAB & NOTEBOOK EXPLORER
# ===========================================================================
with tab_model:
    st.markdown(
        """
        <div class="exec-header">
            <span class="exec-tag">Tasks 1 & 2: NLP Model Development</span>
            <h1 class="exec-title">NLP Model Architecture & Notebook Benchmarks</h1>
            <p class="exec-subtitle">
                Complete technical provenance linking to <code>Vaidsys(Project_1).ipynb</code>, dataset exploration, pipeline architecture, and test-set benchmarks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bm = utils.NOTEBOOK_BENCHMARKS

    nb1, nb2, nb3, nb4 = st.columns(4)

    with nb1:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #1E3A8A !important;">
                <div class="metric-label">Model Accuracy</div>
                <div class="metric-value">{bm['overall_accuracy']*100:.2f}%</div>
                <div class="metric-subtext">Holdout test set accuracy</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with nb2:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #2563EB !important;">
                <div class="metric-label">Macro F1-Score</div>
                <div class="metric-value">{bm['macro_f1']:.4f}</div>
                <div class="metric-subtext">Unweighted class average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with nb3:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #0D9488 !important;">
                <div class="metric-label">Test Set Volume</div>
                <div class="metric-value">{bm['test_samples']:,}</div>
                <div class="metric-subtext">Holdout evaluation reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with nb4:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 5px solid #D97706 !important;">
                <div class="metric-label" style="color: #92400E !important;">Weakest Class</div>
                <div class="metric-value" style="color: #92400E !important; font-size: 1.5rem;">Neutral</div>
                <div class="metric-subtext">F1-Score: 0.37</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    col_rep, col_cm = st.columns([1, 1])

    with col_rep:
        with st.container(border=True):
            st.markdown("<h4 style='color: #0F172A !important; margin-top: 0;'>Test Set Classification Report</h4>", unsafe_allow_html=True)

            report_rows = []
            for cls_name, vals in bm["classification_report"].items():
                report_rows.append({
                    "Sentiment Class": cls_name,
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1-Score": vals["f1-score"],
                    "Test Support": vals["support"],
                })

            st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

            st.markdown(
                """
                <div style="font-size: 0.82rem; color: #334155 !important; font-weight: 500; margin-top: 0.5rem;">
                    <strong style="color: #0F172A !important;">Key Insight:</strong> Positive sentiment dominates with 0.93 F1 due to strong polarized vocabulary.
                    Neutral sentiment achieves 0.37 F1 due to nuanced factual descriptions without explicit positive/negative words.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_cm:
        with st.container(border=True):
            st.markdown("<h4 style='color: #0F172A !important; margin-top: 0;'>Holdout Confusion Matrix</h4>", unsafe_allow_html=True)

            cm_matrix = bm["confusion_matrix"]["matrix"]
            cm_labels = bm["confusion_matrix"]["labels"]

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_matrix,
                    x=[f"Pred {l}" for l in cm_labels],
                    y=[f"True {l}" for l in cm_labels],
                    colorscale="Blues",
                    text=cm_matrix,
                    texttemplate="%{text}",
                    textfont=dict(size=14, family="Plus Jakarta Sans", weight=700),
                    hoverongaps=False,
                )
            )
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#0F172A", family="Plus Jakarta Sans"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(tickfont=dict(color="#0F172A", size=12, weight=700)),
                yaxis=dict(autorange="reversed", tickfont=dict(color="#0F172A", size=12, weight=700)),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("<h3 style='color: #0F172A !important; font-weight: 800; margin-top: 1.5rem;'>End-to-End NLP Pipeline Breakdown</h3>", unsafe_allow_html=True)
    p1, p2 = st.columns(2)

    with p1:
        with st.container(border=True):
            st.markdown(
                f"""
                <h4 style="color: #0F172A !important; margin-top: 0;">1. Data Collection & Preprocessing</h4>
                <ul style="font-size: 0.92rem; color: #0F172A !important; line-height: 1.7; padding-left: 1.25rem;">
                    <li><strong>Source Dataset:</strong> Kaggle Women's E-Commerce Clothing Reviews.</li>
                    <li><strong>Raw Volume:</strong> {bm['raw_records']:,} customer reviews.</li>
                    <li><strong>Data Cleaning:</strong> Imputed missing categorical columns with mode; dropped index; filtered {bm['removed_blanks']:,} empty reviews.</li>
                    <li><strong>Clean Dataset:</strong> {bm['cleaned_records']:,} verified reviews.</li>
                    <li><strong>Label Transformation:</strong>
                        Rating 1–2 &rarr; <code>Negative</code> (10.5%),
                        Rating 3 &rarr; <code>Neutral</code> (12.5%),
                        Rating 4–5 &rarr; <code>Positive</code> (77.1%).
                    </li>
                    <li><strong>Data Split:</strong> Stratified 80% Train ({bm['train_samples']:,}) / 20% Test ({bm['test_samples']:,}).</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )

    with p2:
        with st.container(border=True):
            st.markdown(
                """
                <h4 style="color: #0F172A !important; margin-top: 0;">2. Vectorization & LinearSVC Model</h4>
                <ul style="font-size: 0.92rem; color: #0F172A !important; line-height: 1.7; padding-left: 1.25rem;">
                    <li><strong>Vectorizer:</strong> <code>TfidfVectorizer</code> with unigram and bigram tokenization: <code>ngram_range=(1, 2)</code>.</li>
                    <li><strong>Vocabulary Limit:</strong> Top 50,000 n-gram features with <code>min_df=2</code>.</li>
                    <li><strong>Sublinear TF:</strong> Logarithmic term-frequency dampening: <code>sublinear_tf=True</code>.</li>
                    <li><strong>Classifier:</strong> <code>LinearSVC(class_weight='balanced', C=1.0, random_state=42)</code>.</li>
                    <li><strong>Loss & Penalty:</strong> Squared hinge loss with L2 penalty in One-vs-Rest (OvR) mode.</li>
                    <li><strong>Model Artifact:</strong> Serialized via Joblib to <code>sentiment_model.pkl</code> (3.18 MB).</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 6: PROJECT BLUEPRINT & SCOPE
# ===========================================================================
with tab_blueprint:
    st.markdown(
        """
        <div class="exec-header">
            <span class="exec-tag">Internship Project Specification</span>
            <h1 class="exec-title">Project 1: Sentiment Analysis for Customer Feedback</h1>
            <p class="exec-subtitle">
                Formal project documentation detailing Problem Statement, Objectives, Tasks, Goals, and Scope.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            """
            <div style="border-left: 5px solid #2563EB; padding-left: 1rem;">
                <h3 style="color: #0F172A !important; margin-top: 0; font-weight: 800;">Problem Statement</h3>
                <p style="font-size: 1rem; color: #1E293B !important; line-height: 1.7; margin: 0;">
                    A company receives a large volume of customer feedback across diverse digital channels and wants to understand
                    the sentiments expressed in the feedback. The goal is to develop a sentiment analysis system using artificial
                    intelligence to automatically classify customer feedback as <strong>positive</strong>, <strong>negative</strong>,
                    or <strong>neutral</strong>, empowering leadership with real-time customer satisfaction insights.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b_col1, b_col2 = st.columns(2)

    with b_col1:
        with st.container(border=True):
            st.markdown(
                """
                <h4 style="color: #0F172A !important; margin-top: 0; font-weight: 800;">🎯 Objectives</h4>
                <ol style="font-size: 0.92rem; color: #1E293B !important; line-height: 1.8; padding-left: 1.25rem;">
                    <li><strong>NLP Model Development:</strong> Develop a sentiment analysis model using natural language processing.</li>
                    <li><strong>Classification System:</strong> Implement an end-to-end system to analyze and classify customer feedback.</li>
                    <li><strong>Real-Time Monitoring:</strong> Provide a real-time dashboard for monitoring sentiment trends.</li>
                </ol>

                <h4 style="color: #0F172A !important; margin-top: 1.5rem; font-weight: 800;">🚀 Goals</h4>
                <ol style="font-size: 0.92rem; color: #1E293B !important; line-height: 1.8; padding-left: 1.25rem;">
                    <li><strong>Automation:</strong> Automate sentiment analysis of customer feedback at scale.</li>
                    <li><strong>Actionable Insights:</strong> Provide actionable insights for improving customer satisfaction.</li>
                    <li><strong>Trend Monitoring:</strong> Enable real-time monitoring of sentiment trends.</li>
                </ol>
                """,
                unsafe_allow_html=True,
            )

    with b_col2:
        with st.container(border=True):
            st.markdown(
                """
                <h4 style="color: #0F172A !important; margin-top: 0; font-weight: 800;">⚙️ Key Tasks</h4>
                <ol style="font-size: 0.92rem; color: #1E293B !important; line-height: 1.8; padding-left: 1.25rem;">
                    <li><strong>Collect & Preprocess:</strong> Collect and preprocess customer feedback data (handled in <code>Vaidsys(Project_1).ipynb</code>).</li>
                    <li><strong>Model Training:</strong> Train a machine learning model for sentiment analysis (LinearSVC + TF-IDF).</li>
                    <li><strong>Real-Time Inference:</strong> Implement real-time sentiment classification for immediate feedback.</li>
                    <li><strong>Dashboard Development:</strong> Develop an executive dashboard for visualizing sentiment trends.</li>
                </ol>

                <h4 style="color: #0F172A !important; margin-top: 1.5rem; font-weight: 800;">🌐 Scope</h4>
                <ol style="font-size: 0.92rem; color: #1E293B !important; line-height: 1.8; padding-left: 1.25rem;">
                    <li>Natural language processing for sentiment analysis.</li>
                    <li>Machine learning model training and serialization.</li>
                    <li>Real-time sentiment classification and explainability.</li>
                    <li>Dashboard development for interactive visualization.</li>
                </ol>
                """,
                unsafe_allow_html=True,
            )
