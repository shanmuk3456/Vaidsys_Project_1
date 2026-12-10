"""
Advanced Utilities for Customer Sentiment Analysis Dashboard.
Features model loading, explainable AI keyword extraction, decision margin scoring,
batch processing, business recommendation generation, and benchmark metadata.
Includes high-contrast theme and segmented pill-tab navigation styling.
"""

import os
import warnings
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning


# Visual palette matching professional SaaS analytics with guaranteed high contrast
SENTIMENT_CONFIG = {
    "Positive": {
        "color": "#10B981",          # Emerald
        "bg_color": "#ECFDF5",
        "border_color": "#A7F3D0",
        "text_color": "#065F46",
        "icon": "🟢",
        "badge": "Positive",
        "action_tag": "Retention & Amplification",
    },
    "Neutral": {
        "color": "#D97706",          # Deep Amber for high contrast
        "bg_color": "#FFFBEB",
        "border_color": "#FDE68A",
        "text_color": "#92400E",
        "icon": "🟡",
        "badge": "Neutral",
        "action_tag": "Feature Calibration & Follow-up",
    },
    "Negative": {
        "color": "#EF4444",          # Crimson
        "bg_color": "#FEF2F2",
        "border_color": "#FECACA",
        "text_color": "#991B1B",
        "icon": "🔴",
        "badge": "Negative",
        "action_tag": "Immediate Service Recovery",
    },
}

# Ground truth benchmarks documented directly in Vaidsys(Project_1).ipynb
NOTEBOOK_BENCHMARKS = {
    "dataset_name": "Women's E-Commerce Clothing Reviews",
    "source": "Kaggle (nicapotato/womens-ecommerce-clothing-reviews)",
    "raw_records": 23486,
    "cleaned_records": 22641,
    "removed_blanks": 845,
    "train_samples": 18112,
    "test_samples": 4529,
    "split_ratio": "80% Train / 20% Stratified Test",
    "overall_accuracy": 0.8240,
    "macro_f1": 0.6112,
    "classes": ["Negative", "Neutral", "Positive"],
    "classification_report": {
        "Negative": {"precision": 0.55, "recall": 0.52, "f1-score": 0.53, "support": 474},
        "Neutral": {"precision": 0.41, "recall": 0.35, "f1-score": 0.37, "support": 565},
        "Positive": {"precision": 0.91, "recall": 0.94, "f1-score": 0.93, "support": 3490},
    },
    "training_distribution": {
        "Positive": 77.1,
        "Neutral": 12.5,
        "Negative": 10.5,
    },
    "confusion_matrix": {
        "labels": ["Negative", "Neutral", "Positive"],
        "matrix": [
            [247, 72, 155],    # Actual Negative
            [98, 198, 269],    # Actual Neutral
            [104, 212, 3174],  # Actual Positive
        ],
    },
}


@st.cache_resource(show_spinner=False)
def load_sentiment_model(model_path: str = "sentiment_model.pkl") -> Any:
    """Safely load the pre-trained scikit-learn Pipeline from disk."""
    if not os.path.exists(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, model_path)
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. "
                "Ensure 'sentiment_model.pkl' is placed in the project directory."
            )

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
            model = joblib.load(model_path)

        if not hasattr(model, "predict"):
            raise ValueError("Loaded object does not implement a 'predict' method.")

        return model
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{model_path}': {str(exc)}") from exc


def format_sentiment_label(raw_label: str) -> str:
    """Format raw prediction string to Title Case."""
    cleaned = str(raw_label).strip().capitalize()
    if cleaned in ("Positive", "Neutral", "Negative"):
        return cleaned
    return cleaned


def validate_review_input(text: Optional[str]) -> Tuple[bool, str]:
    """Validate customer feedback text."""
    if text is None:
        return False, "Review text cannot be empty."

    cleaned = text.strip()
    if not cleaned:
        return False, "Review text cannot be blank or contain only whitespace."

    if len(cleaned) < 2:
        return False, "Review is too brief. Please enter a meaningful customer statement."

    return True, cleaned


def explain_prediction(model: Any, text: str) -> Dict[str, Any]:
    """Explain model prediction using decision function margins and TF-IDF feature weights."""
    is_valid, validation_msg_or_cleaned = validate_review_input(text)
    if not is_valid:
        raise ValueError(validation_msg_or_cleaned)

    cleaned_text = validation_msg_or_cleaned
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["classifier"]
    classes = list(clf.classes_)

    vec = tfidf.transform([cleaned_text])
    pred_raw = clf.predict(vec)[0]
    pred_formatted = format_sentiment_label(pred_raw)
    pred_idx = classes.index(pred_raw)

    dec_values = clf.decision_function(vec)[0]
    margin_scores = {
        format_sentiment_label(cls_name): round(float(dec_values[i]), 3)
        for i, cls_name in enumerate(classes)
    }

    feature_names = tfidf.get_feature_names_out()
    nz_indices = vec.nonzero()[1]
    word_contributions = []

    for idx in nz_indices:
        word = feature_names[idx]
        weight = float(clf.coef_[pred_idx, idx] * vec[0, idx])
        word_contributions.append((word, round(weight, 4)))

    word_contributions.sort(key=lambda x: x[1], reverse=True)
    top_positive_drivers = [w for w, score in word_contributions if score > 0][:5]
    top_negative_drags = [w for w, score in word_contributions if score < 0][:5]

    recommendation = generate_actionable_insight(pred_formatted, cleaned_text, top_positive_drivers)

    return {
        "sentiment": pred_formatted,
        "clean_text": cleaned_text,
        "margins": margin_scores,
        "primary_margin": margin_scores.get(pred_formatted, 0.0),
        "top_drivers": top_positive_drivers,
        "top_drags": top_negative_drags,
        "recommendation": recommendation,
    }


def generate_actionable_insight(sentiment: str, text: str, key_terms: List[str]) -> Dict[str, str]:
    """Generate business recommendations based on sentiment and keyword context."""
    t_lower = text.lower()

    if sentiment == "Negative":
        if any(w in t_lower for w in ["tore", "fabric", "material", "quality", "cheap", "zipper", "seam"]):
            return {
                "category": "Quality Assurance & Production",
                "urgency": "High (P1)",
                "action": "Flag item for QA fabric inspection. Sourcing team should audit supplier batch quality.",
                "response": "Offer immediate prepaid return label + 100% refund with 15% goodwill loyalty credit.",
            }
        elif any(w in t_lower for w in ["size", "fit", "fitting", "tight", "loose", "large", "small", "cut"]):
            return {
                "category": "Fit & Sizing Calibration",
                "urgency": "Medium (P2)",
                "action": "Update product sizing chart and append fit warning badge on product detail page.",
                "response": "Initiate complimentary size exchange with expedited 2-day delivery.",
            }
        elif any(w in t_lower for w in ["service", "support", "unresponsive", "refund", "never", "email"]):
            return {
                "category": "Customer Support Escalation",
                "urgency": "Critical (P0)",
                "action": "Auto-escalate ticket to Tier-2 supervisor queue. Check response SLA breach.",
                "response": "Direct phone or personalized outreach within 2 hours to resolve issue.",
            }
        else:
            return {
                "category": "General Customer Care",
                "urgency": "Medium (P2)",
                "action": "Log complaint in retention dashboard and track repeat incident counts.",
                "response": "Send empathetic acknowledgment with satisfaction recovery voucher.",
            }

    elif sentiment == "Neutral":
        if any(w in t_lower for w in ["however", "but", "although", "different", "color"]):
            return {
                "category": "Product Description Clarity",
                "urgency": "Low (P3)",
                "action": "Audit product photography and description for color and specification fidelity.",
                "response": "Send friendly follow-up survey asking what could have made the experience 5 stars.",
            }
        else:
            return {
                "category": "Engagement Opportunity",
                "urgency": "Low (P3)",
                "action": "Monitor item review drift. Neutral reviews often indicate moderate satisfaction.",
                "response": "Invite customer to join product feedback panel or suggest complementary items.",
            }

    else:  # Positive
        return {
            "category": "Advocacy & Retention",
            "urgency": "Delight Opportunity",
            "action": "Candidate for social proof testimonial, marketing showcase, and influencer outreach.",
            "response": "Send thank-you email with VIP reward points and invite to write a verified review.",
        }


def predict_single_review(model: Any, text: str) -> str:
    """Predict sentiment label for a single review string."""
    is_valid, result = validate_review_input(text)
    if not is_valid:
        raise ValueError(result)
    raw_pred = model.predict([result])[0]
    return format_sentiment_label(raw_pred)


def predict_batch_reviews(model: Any, texts: List[str]) -> List[str]:
    """Batch predict sentiments for a list of review texts."""
    if not texts:
        return []
    raw_preds = model.predict(texts)
    return [format_sentiment_label(p) for p in raw_preds]


def process_uploaded_csv(
    model: Any,
    df: pd.DataFrame,
    text_column: str,
    category_column: Optional[str] = None,
    rating_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Process an uploaded DataFrame for batch sentiment analysis."""
    if df.empty:
        raise ValueError("The uploaded CSV file contains no data rows.")

    if text_column not in df.columns:
        raise ValueError(f"Selected column '{text_column}' was not found in the uploaded file.")

    annotated_df = df.copy()
    text_series = annotated_df[text_column].astype(str)

    is_valid_mask = (
        annotated_df[text_column].notna()
        & (text_series.str.strip() != "")
        & (text_series.str.strip().str.lower() != "nan")
    )

    valid_count = int(is_valid_mask.sum())
    blank_count = len(annotated_df) - valid_count

    annotated_df["Predicted Sentiment"] = "Skipped (Empty / Missing)"

    if valid_count > 0:
        valid_texts = text_series[is_valid_mask].str.strip().tolist()
        valid_predictions = predict_batch_reviews(model, valid_texts)
        annotated_df.loc[is_valid_mask, "Predicted Sentiment"] = valid_predictions

    valid_preds_series = annotated_df.loc[is_valid_mask, "Predicted Sentiment"]
    stats = calculate_summary_stats(valid_preds_series.tolist())
    stats["total_rows"] = len(annotated_df)
    stats["analyzed_rows"] = valid_count
    stats["blank_rows"] = blank_count

    category_breakdown = {}
    if category_column and category_column in annotated_df.columns:
        valid_sub = annotated_df[is_valid_mask]
        cat_group = (
            valid_sub.groupby([category_column, "Predicted Sentiment"])
            .size()
            .unstack(fill_value=0)
        )
        category_breakdown = cat_group.to_dict(orient="index")
    stats["category_breakdown"] = category_breakdown

    return annotated_df, stats


def calculate_summary_stats(sentiments: Union[List[str], pd.Series]) -> Dict[str, Any]:
    """Calculate counts, percentages, and Net Sentiment Score (NSS)."""
    if isinstance(sentiments, pd.Series):
        items = sentiments.tolist()
    else:
        items = list(sentiments)

    valid_items = [s for s in items if s in ("Positive", "Neutral", "Negative")]
    total = len(valid_items)

    pos_count = valid_items.count("Positive")
    neu_count = valid_items.count("Neutral")
    neg_count = valid_items.count("Negative")

    pos_pct = round((pos_count / total * 100.0), 1) if total > 0 else 0.0
    neu_pct = round((neu_count / total * 100.0), 1) if total > 0 else 0.0
    neg_pct = round((neg_count / total * 100.0), 1) if total > 0 else 0.0

    net_sentiment_score = round(pos_pct - neg_pct, 1)
    csat_index = round((pos_count * 100 + neu_count * 50) / total, 1) if total > 0 else 0.0

    return {
        "total": total,
        "positive_count": pos_count,
        "positive_pct": pos_pct,
        "neutral_count": neu_count,
        "neutral_pct": neu_pct,
        "negative_count": neg_count,
        "negative_pct": neg_pct,
        "net_sentiment_score": net_sentiment_score,
        "csat_index": csat_index,
    }


def get_seed_reviews_for_dashboard(model: Any) -> List[Dict[str, Any]]:
    """Generate realistic seed reviews derived from ecommerce_sample_feedback.csv."""
    csv_path = "ecommerce_sample_feedback.csv"
    if not os.path.exists(csv_path):
        return []

    try:
        sample_df = pd.read_csv(csv_path)
        records = []
        now = datetime.now()

        for i, row in sample_df.iterrows():
            text = str(row["Review_Text"]).strip()
            pred = predict_single_review(model, text)
            time_offset = timedelta(days=(len(sample_df) - i) // 6, hours=(i * 3) % 24, minutes=(i * 17) % 60)
            item_time = (now - time_offset).strftime("%Y-%m-%d %H:%M:%S")

            records.append({
                "review": text,
                "sentiment": pred,
                "timestamp": item_time,
                "department": str(row.get("Department_Name", "General")),
                "rating": int(row.get("Rating", 3)),
                "id": str(row.get("Feedback_ID", f"FB-{1000+i}")),
            })
        return records
    except Exception:
        return []


def get_custom_css() -> str:
    """Return high-contrast CSS styling with executive segmented navigation tabs."""
    return """
    <style>
        /* Base page styling */
        .stApp {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }

        /* Top Executive Header */
        .exec-header {
            background: linear-gradient(135deg, #090D16 0%, #172554 50%, #1E3A8A 100%) !important;
            border-radius: 14px;
            padding: 1.5rem 1.85rem;
            color: #FFFFFF !important;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 20px -4px rgba(15, 23, 42, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }

        .exec-title {
            font-size: 1.8rem !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
            margin: 0 !important;
            letter-spacing: -0.03em;
        }

        .exec-subtitle {
            font-size: 0.92rem !important;
            color: #93C5FD !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0 !important;
            line-height: 1.5;
        }

        .exec-tag {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255, 255, 255, 0.15) !important;
            color: #FFFFFF !important;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 700;
            border: 1px solid rgba(255, 255, 255, 0.25);
        }

        /* HIGH-END SEGMENTED TABS (Transforming options into modern tabs) */
        div[data-baseweb="tab-list"] {
            background-color: #FFFFFF !important;
            border-radius: 12px !important;
            padding: 0.4rem !important;
            border: 1.5px solid #E2E8F0 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
            gap: 6px !important;
            margin-bottom: 1.5rem !important;
            overflow-x: auto !important;
        }

        button[data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.6rem 1.15rem !important;
            font-size: 0.92rem !important;
            font-weight: 700 !important;
            color: #475569 !important;
            border: none !important;
            transition: all 0.15s ease-in-out !important;
            white-space: nowrap !important;
            background: transparent !important;
        }

        button[data-baseweb="tab"]:hover {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #1E3A8A !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.28) !important;
        }

        /* Metric KPI Card */
        .metric-card {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
            color: #0F172A !important;
        }

        .metric-label {
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.06em !important;
            color: #475569 !important;
            margin-bottom: 0.3rem !important;
        }

        .metric-value {
            font-size: 1.8rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }

        .metric-subtext {
            font-size: 0.78rem !important;
            color: #64748B !important;
            margin-top: 0.3rem !important;
            font-weight: 600 !important;
        }

        /* Sentiment Badges */
        .badge-positive {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background-color: #ECFDF5 !important;
            color: #065F46 !important;
            border: 1.5px solid #10B981 !important;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.85rem !important;
            font-weight: 800 !important;
        }

        .badge-neutral {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background-color: #FFFBEB !important;
            color: #92400E !important;
            border: 1.5px solid #F59E0B !important;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.85rem !important;
            font-weight: 800 !important;
        }

        .badge-negative {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background-color: #FEF2F2 !important;
            color: #991B1B !important;
            border: 1.5px solid #EF4444 !important;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.85rem !important;
            font-weight: 800 !important;
        }

        /* Word chips */
        .word-chip {
            display: inline-block;
            background: #F1F5F9 !important;
            color: #0F172A !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            padding: 0.25rem 0.6rem;
            border-radius: 6px;
            margin: 0.2rem;
            border: 1px solid #CBD5E1 !important;
        }

        .word-chip-pos {
            background: #D1FAE5 !important;
            color: #065F46 !important;
            border-color: #6EE7B7 !important;
        }

        .word-chip-neg {
            background: #FEE2E2 !important;
            color: #991B1B !important;
            border-color: #FCA5A5 !important;
        }

        .word-chip-neu {
            background: #FEF3C7 !important;
            color: #92400E !important;
            border-color: #FCD34D !important;
        }

        /* Highlight card inside result section */
        .result-box-inner {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 10px;
            padding: 1.15rem;
            color: #0F172A !important;
        }

        /* Streamlit widget high contrast fixes */
        div[data-baseweb="textarea"] textarea {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
            font-size: 0.95rem !important;
        }

        div[data-baseweb="select"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }

        h1, h2, h3, h4, h5, h6 {
            color: #0F172A !important;
        }

        p, span, label {
            color: #334155;
        }

        /* Sidebar styling - Clean modern cards */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1.5px solid #E2E8F0 !important;
        }

        /* Native container borders */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border-radius: 12px !important;
            border-color: #E2E8F0 !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03) !important;
        }
    </style>
    """
