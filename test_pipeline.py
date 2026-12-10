"""
Runnable assert-based self-check for the Customer Sentiment Analyzer pipeline.
Tests model loading, single prediction, explainable AI, input validation,
batch DataFrame processing, and statistical calculations.
No external test framework required.
"""

import sys
import pandas as pd
import utils


def run_checks():
    print("[1/6] Testing model loading...")
    model = utils.load_sentiment_model("sentiment_model.pkl")
    assert model is not None, "Loaded model cannot be None"
    assert hasattr(model, "predict"), "Model must have a predict method"
    print("  -> Passed: Model loaded successfully.")

    print("[2/6] Testing single review inference...")
    pos_res = utils.predict_single_review(model, "I absolutely love this dress. The quality is excellent!")
    assert pos_res == "Positive", f"Expected 'Positive', got {pos_res}"

    neg_res = utils.predict_single_review(model, "Terrible quality. The fabric tore after one wash.")
    assert neg_res == "Negative", f"Expected 'Negative', got {neg_res}"
    print(f"  -> Passed: Single predictions verified (Positive: '{pos_res}', Negative: '{neg_res}').")

    print("[3/6] Testing explainable AI and decision margins...")
    exp = utils.explain_prediction(model, "I absolutely love this dress! The fabric is comfortable and flattering.")
    assert exp["sentiment"] == "Positive", f"Expected Positive, got {exp['sentiment']}"
    assert "Positive" in exp["margins"], "Margin scores missing Positive key"
    assert "recommendation" in exp, "Recommendation object missing"
    assert len(exp["top_drivers"]) > 0, "Top drivers should not be empty for rich positive text"
    print(f"  -> Passed: Explainable AI verified. Top drivers: {exp['top_drivers']}, Margins: {exp['margins']}.")

    print("[4/6] Testing input validation...")
    valid, msg = utils.validate_review_input("")
    assert not valid, "Empty string should be invalid"

    valid, msg = utils.validate_review_input("    \n\t  ")
    assert not valid, "Whitespace string should be invalid"

    valid, cleaned = utils.validate_review_input("   Great item!   ")
    assert valid and cleaned == "Great item!", f"Expected trimmed text, got '{cleaned}'"
    print("  -> Passed: Input validation handles empty/whitespace inputs safely.")

    print("[5/6] Testing batch DataFrame processing...")
    test_df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "feedback": [
            "Super fast shipping and excellent quality!",
            "",  # empty string
            "Defective part and terrible experience.",
            None,  # null value
        ],
        "department": ["Dresses", "Tops", "Jackets", "Bottoms"],
    })

    annotated, stats = utils.process_uploaded_csv(model, test_df, "feedback", category_column="department")
    assert len(annotated) == 4, "Row count must be preserved"
    assert "Predicted Sentiment" in annotated.columns, "Annotated column missing"
    assert stats["total_rows"] == 4, "Total rows mismatch"
    assert stats["analyzed_rows"] == 2, f"Expected 2 analyzed rows, got {stats['analyzed_rows']}"
    assert stats["blank_rows"] == 2, f"Expected 2 blank rows, got {stats['blank_rows']}"
    assert annotated.loc[0, "Predicted Sentiment"] == "Positive", "Row 0 should be Positive"
    assert annotated.loc[2, "Predicted Sentiment"] == "Negative", "Row 2 should be Negative"
    assert annotated.loc[1, "Predicted Sentiment"] == "Skipped (Empty / Missing)", "Empty row should be skipped"
    assert annotated.loc[3, "Predicted Sentiment"] == "Skipped (Empty / Missing)", "None row should be skipped"
    print("  -> Passed: Batch processing handles nulls, blanks, and valid rows correctly.")

    print("[6/6] Testing summary statistics & Net Sentiment Score...")
    sample_sentiments = ["Positive", "Positive", "Positive", "Neutral", "Negative"]
    calc_stats = utils.calculate_summary_stats(sample_sentiments)
    assert calc_stats["total"] == 5, "Total count mismatch"
    assert calc_stats["positive_count"] == 3, "Positive count mismatch"
    assert calc_stats["positive_pct"] == 60.0, "Positive pct mismatch"
    assert calc_stats["neutral_count"] == 1, "Neutral count mismatch"
    assert calc_stats["neutral_pct"] == 20.0, "Neutral pct mismatch"
    assert calc_stats["negative_count"] == 1, "Negative count mismatch"
    assert calc_stats["negative_pct"] == 20.0, "Negative pct mismatch"
    assert calc_stats["net_sentiment_score"] == 40.0, f"Expected NSS 40.0, got {calc_stats['net_sentiment_score']}"

    empty_stats = utils.calculate_summary_stats([])
    assert empty_stats["total"] == 0 and empty_stats["positive_pct"] == 0.0, "Empty stats mismatch"
    print("  -> Passed: Summary statistics and Net Sentiment Score verified.")

    print("\nALL 6 PIPELINE CHECKS PASSED SUCCESSFULLY! Ready for deployment.")


if __name__ == "__main__":
    run_checks()
