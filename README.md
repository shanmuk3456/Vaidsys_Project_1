# Customer Sentiment Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/)

An end-to-end NLP sentiment classification system and interactive analytics dashboard that categorizes customer feedback into **Positive**, **Neutral**, or **Negative** sentiment with explainable feature attribution and batch CSV processing.

The application runs on an offline, pre-trained `TfidfVectorizer` + `LinearSVC` pipeline (`sentiment_model.pkl`) developed and evaluated in [`Vaidsys(Project_1).ipynb`](Vaidsys(Project_1).ipynb).

---

## Table of Contents

- [Overview](#overview)
- [Key Capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Model Specifications & Evaluation](#model-specifications--evaluation)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Limitations & Design Notes](#limitations--design-notes)

---

## Overview

High-volume customer feedback across e-commerce channels requires automated triage to surface product defects, sizing issues, and service gaps without manual review. This platform combines a lightweight linear NLP classifier with an executive Streamlit interface to deliver:

- **Real-time inference** with per-class decision margin transparency and n-gram attribution.
- **High-throughput batch scoring** with safe handling of malformed or missing text entries.
- **Actionable reporting** via Net Sentiment Score (NSS), departmental breakdowns, and trend tracking.

---

## Key Capabilities

| Module | Description |
| :--- | :--- |
| **Executive Overview** | Tracks total feedback volume, Net Sentiment Score (NSS), sentiment distribution (bar and donut charts), departmental breakdowns, and a searchable interaction feed with CSV export. |
| **Real-Time Classifier & Explainability** | Computes signed decision-function margins ($w \cdot x + b$) for all three classes, extracts top contributing TF-IDF n-grams, and generates departmental triage recommendations. |
| **Sentiment Trends & Insights** | Visualizes volume and NSS trajectories over time alongside key delight drivers and recurring pain points. |
| **Batch CSV Analysis** | Processes uploaded CSV datasets with flexible column mapping (Review Text, Department/Category, Rating), skips empty/null rows without failing, and exports an annotated CSV preserving original row order. |
| **NLP Model Lab** | Displays holdout test-set metrics, confusion matrix, and dataset preprocessing provenance from [`Vaidsys(Project_1).ipynb`](Vaidsys(Project_1).ipynb). |
| **Project Blueprint** | Documents the project problem statement, objectives, scope, and deliverables. |

---

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Offline Training (Vaidsys(Project_1).ipynb)"]
        A["Kaggle Reviews<br/>(23,486 raw -> 22,641 clean)"] --> B["Stratified 80/20 Split<br/>(18,112 train / 4,529 test)"]
        B --> C["TfidfVectorizer + LinearSVC"]
        C --> D["sentiment_model.pkl"]
    end

    subgraph Inference ["Production Dashboard (app.py & utils.py)"]
        D --> E["Single Review Inference<br/>& Decision Margins"]
        D --> F["Batch CSV Scoring<br/>& Annotated Export"]
        E --> G["Streamlit + Plotly UI"]
        F --> G
    end
```

---

## Model Specifications & Evaluation

### Dataset Provenance
- **Source**: Kaggle Women's E-Commerce Clothing Reviews (`nicapotato/womens-ecommerce-clothing-reviews`)
- **Preprocessing**: Mode imputation for missing categorical fields; removal of 845 empty reviews, yielding **22,641** valid records from **23,486** raw rows.
- **Label Mapping**:
  - Rating $\le 2 \rightarrow$ `Negative` (10.5%)
  - Rating $= 3 \rightarrow$ `Neutral` (12.5%)
  - Rating $\ge 4 \rightarrow$ `Positive` (77.1%)
- **Data Split**: Stratified 80/20 split (**18,112** training samples / **4,529** test samples).

### Pipeline Configuration

| Component | Configuration |
| :--- | :--- |
| **Vectorizer** | `TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=2, lowercase=True)` |
| **Classifier** | `LinearSVC(class_weight="balanced", C=1.0, loss="squared_hinge", penalty="l2", multi_class="ovr", random_state=42)` |

### Holdout Test Performance ($N = 4,529$)

| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | 0.91 | 0.94 | 0.93 | 3,490 |
| **Negative** | 0.55 | 0.52 | 0.53 | 474 |
| **Neutral** | 0.41 | 0.35 | 0.37 | 565 |
| **Macro Average** | 0.62 | 0.60 | **0.6112** | 4,529 |
| **Overall Accuracy** | — | — | **82.40%** | 4,529 |

---

## Getting Started

### Prerequisites
- Python 3.9 or higher
- `pip` package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd <repo-directory>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   ```
   - **Linux / macOS**:
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell)**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Verification

Run the standalone self-check suite (6 assertions covering model loading, single-review inference, explainable AI margins, input validation, batch CSV processing, and Net Sentiment Score calculation):

```bash
python test_pipeline.py
```

### Launch

Start the Streamlit server:

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`.

---

## Usage

- **Single Review Analysis**: Navigate to **Real-Time Classifier & Explainable AI**, enter customer feedback or select a preset sample, and inspect the predicted class, hyperplane margins, top TF-IDF n-gram drivers, and recommended follow-up action.
- **Batch Processing**: Navigate to **Enterprise Batch CSV Analysis** and upload [`ecommerce_sample_feedback.csv`](ecommerce_sample_feedback.csv) (30 sample records) or any custom CSV. Map the text column (and optional category/rating columns) to generate predictions and download the annotated CSV.
- **Model Retraining**: Open [`Vaidsys(Project_1).ipynb`](Vaidsys(Project_1).ipynb) in Jupyter or Google Colab to modify preprocessing, tune hyperparameters, and export an updated `sentiment_model.pkl`.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                # Streamlit theme and server configuration
├── app.py                         # Streamlit dashboard application
├── utils.py                       # Model loading, explainability, batch processing & styling
├── sentiment_model.pkl            # Pre-trained TfidfVectorizer + LinearSVC pipeline
├── Vaidsys(Project_1).ipynb       # Model training and evaluation notebook
├── ecommerce_sample_feedback.csv  # Sample dataset (30 e-commerce customer reviews)
├── test_pipeline.py               # Standalone pipeline self-check suite
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation
```

---

## Limitations & Design Notes

- **Neutral Class Ambiguity**: The `Neutral` class achieves an F1-score of `0.37` on the holdout set. Reviews with mixed sentiment (e.g., *"The fit is fine, however the color was slightly darker"*) frequently sit near linear decision boundaries between `Positive` and `Negative`.
- **Class Imbalance**: The source dataset is skewed toward `Positive` reviews (77.1%). `class_weight="balanced"` is enabled in `LinearSVC` to mitigate majority-class bias during training.
- **Domain Specificity**: The serialized model is trained on women's apparel e-commerce reviews; applying it to unrelated domains may require retraining via [`Vaidsys(Project_1).ipynb`](Vaidsys(Project_1).ipynb).
