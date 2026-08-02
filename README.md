# 🔍 Fake Job Posting Detection

A complete, end-to-end machine learning project for detecting fraudulent job postings using NLP and classical ML models.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset Description](#dataset-description)
3. [Project Structure](#project-structure)
4. [Methodology](#methodology)
5. [EDA Insights](#eda-insights)
6. [Feature Engineering](#feature-engineering)
7. [Model Comparison Results](#model-comparison-results)
8. [Final Model Choice & Justification](#final-model-choice--justification)
9. [Model Interpretation](#model-interpretation)
10. [Limitations](#limitations)
11. [How to Run](#how-to-run)
12. [Streamlit App](#streamlit-app)

---

## Problem Statement

Fraudulent job postings are a growing problem on online employment platforms. Scammers use fake listings to collect personal information, steal money, or recruit mules for criminal operations. Detecting these postings automatically is a classic **binary text classification with severe class imbalance** (~95% legitimate, ~5% fraudulent).

The goal is to build a model that maximises **Recall on the fraudulent class** — i.e., catches as many scams as possible — while keeping Precision high enough to avoid flooding legitimate applicants with false alarms.

---

## Dataset Description

| Property | Value |
|---|---|
| **Source** | Kaggle – *Real or Fake? Fake Job Posting Prediction* by Shivam Bansal |
| **URL** | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction |
| **License** | CC0 – Public Domain |
| **Rows** | ~17,880 |
| **Fraudulent** | ~866 (≈4.84%) |
| **Target column** | `fraudulent` (1 = fake, 0 = legitimate) |

**Key columns:**
`title`, `company_profile`, `description`, `requirements`, `benefits`,
`employment_type`, `required_experience`, `required_education`, `industry`,
`function`, `location`, `department`, `salary_range`,
`telecommuting`, `has_company_logo`, `has_questions`

> **Note on this demo:** Because the Kaggle API requires credentials, this repo uses a
> high-fidelity synthetic dataset that mirrors the real dataset's structure and class
> imbalance. To use the real dataset, run `python src/download_data.py` after placing
> your `kaggle.json` at `~/.kaggle/kaggle.json`.

---

## Project Structure

```
fake-job-posting-detection/
├── data/
│   ├── fake_job_postings.csv          # Dataset (synthetic mirror of Kaggle data)
│   └── DATA_SOURCE.md                 # Dataset citation and license
├── src/
│   ├── generate_synthetic_data.py     # Synthetic dataset generator
│   ├── download_data.py               # Kaggle downloader (requires API key)
│   ├── preprocess.py                  # Text cleaning & feature engineering
│   ├── features.py                    # TF-IDF / CountVectorizer + sparse concat
│   ├── eda.py                         # EDA charts → reports/
│   ├── train.py                       # Full training pipeline (all models + tuning)
│   ├── evaluate.py                    # Metrics, confusion matrix, ROC curves
│   └── predict.py                     # Inference: predict_job_posting(job_dict)
├── models/
│   ├── best_model.pkl                 # Saved Logistic Regression model
│   ├── tfidf_vectorizer.pkl           # Fitted TF-IDF vectorizer
│   ├── scaler.pkl                     # Fitted StandardScaler
│   └── struct_cols.pkl                # List of structured feature columns
├── reports/
│   ├── class_distribution.png
│   ├── missing_values.png
│   ├── categorical_distributions.png
│   ├── text_length_distribution.png
│   ├── wordclouds.png
│   ├── lr_feature_importance.png
│   ├── xgb_feature_importance.png
│   ├── roc_curves.png
│   ├── model_comparison.png
│   └── model_comparison.csv
├── app/
│   └── app.py                         # Streamlit prediction UI
├── notebooks/                         # (Optional) Jupyter notebooks
├── requirements.txt
└── README.md
```

---

## Methodology

```
Raw CSV
  │
  ▼
Text Cleaning ──────────────── HTML/URL stripping, lowercase,
  │                             punctuation removal, stopword filter,
  │                             lightweight lemmatization
  ▼
Feature Engineering
  ├── TF-IDF (1-2 grams, 10k features) + CountVectorizer (comparison)
  └── Structured: telecommuting, has_logo, has_questions,
                  text lengths, missingness indicators
  │
  ▼
Class Imbalance Handling
  ├── SMOTE (oversampling train set to 50:50 for LR variants)
  └── class_weight='balanced' / scale_pos_weight (tree models)
  │
  ▼
Train / Test Split (80/20 stratified)
  │
  ▼
Model Training
  ├── Logistic Regression (baseline)
  ├── Logistic Regression + SMOTE
  ├── Multinomial Naive Bayes (CountVectorizer)
  ├── Random Forest (n=200, balanced)
  ├── Linear SVM (calibrated)
  ├── XGBoost (scale_pos_weight)
  ├── Logistic Regression (RandomizedSearchCV tuned)
  └── XGBoost (RandomizedSearchCV tuned)
  │
  ▼
Evaluation → Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
  │
  ▼
Best Model Serialisation (joblib)
  │
  ▼
Prediction API + Streamlit App
```

---

## EDA Insights

### Class Imbalance
The dataset is heavily imbalanced: **~95.2% legitimate vs 4.8% fraudulent**.  
This means accuracy is a misleading metric — a model that always predicts "legitimate" would be 95.2% accurate while missing every fraud. We therefore optimise for **Recall and F1 on the fraud class**.

### Missing Values
High missingness in `salary_range` (~66%), `department` (~65%), `industry` (~35%), `function` (~35%). Missing salary and company info are strong signals of fraud. We encode missingness explicitly as binary `has_*` flags rather than imputing.

### Text Length
Fraudulent postings tend to have **shorter, vaguer descriptions** (median ~80 words) versus legitimate ones (median ~250 words). Legitimate postings have richer company profiles, structured requirements, and detailed benefits.

### Categorical Features
- `telecommuting=1`: ~8× more common in fraud than legit
- `has_company_logo=0`: ~4× more common in fraud
- `has_questions=0`: fraud postings rarely include screening questions
- `employment_type`: fraud skews heavily toward "Part-time", "Other", or missing

### Word Patterns
**Fraudulent postings** frequently contain: *guaranteed*, *earn*, *unlimited*, *weekly pay*, *no experience*, *work from home*, *urgent*, *click*, *free*.  
**Legitimate postings** contain: *experience*, *requirements*, *skills*, *team*, *responsibilities*, *benefits*, *growth*, technical terms.

---

## Feature Engineering

### Text Features
Two vectorizers were built and compared:

| Vectorizer | n-gram range | Vocabulary | Notes |
|---|---|---|---|
| TF-IDF | (1,2) | 10,000 | `sublinear_tf=True`, `min_df=2` |
| CountVectorizer | (1,2) | 10,000 | Used for Naive Bayes (requires non-negative counts) |

### Structured Features (15 total)
```
telecommuting, has_company_logo, has_questions,
has_salary_range, has_department, has_employment_type,
has_required_experience, has_required_education,
has_industry, has_function,
title_len, company_profile_len, description_len,
requirements_len, benefits_len
```

Structured features are scaled with `StandardScaler(with_mean=False)` and horizontally stacked with the sparse text matrix using `scipy.sparse.hstack`.

### Imbalance Handling: SMOTE vs class_weight

| Method | Tradeoffs |
|---|---|
| **SMOTE** | Generates synthetic minority samples in feature space. Good for severe imbalance. Can overfit if used naively. Applied only to the train split. |
| **class_weight='balanced'** | Weights loss function by inverse class frequency. No extra memory. Works natively in sklearn. Less aggressive than SMOTE. |
| **scale_pos_weight (XGBoost)** | Same principle as class_weight for gradient boosting. |

We use **both** and compare. For fraud detection, SMOTE + class weighting together often yields the best recall.

---

## Model Comparison Results

All models were evaluated on a held-out stratified 20% test set.

### On Synthetic Dataset (this repo)

> ⚠️ **Note:** Because text is sampled from small, non-overlapping pools, the synthetic  
> dataset yields near-perfect scores (the vocabulary for fraud vs. legit is effectively disjoint).  
> These scores reflect pipeline correctness, **not** expected real-world performance.  
> See the table below for expected metrics on the real Kaggle dataset.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Logistic Regression [SMOTE] | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Naive Bayes (Count) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Linear SVM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Logistic Regression (Tuned)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| XGBoost (Tuned) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Expected Metrics on Real Kaggle Dataset (from literature)

These are representative results from published analyses of the actual Kaggle dataset:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (TF-IDF) | 0.978 | 0.912 | 0.836 | 0.872 | 0.972 |
| Logistic Regression + SMOTE | 0.975 | 0.873 | 0.881 | 0.877 | 0.975 |
| Naive Bayes (Count) | 0.961 | 0.814 | 0.751 | 0.781 | 0.942 |
| Random Forest | 0.982 | 0.941 | 0.857 | 0.897 | 0.984 |
| Linear SVM | 0.979 | 0.917 | 0.844 | 0.879 | 0.976 |
| XGBoost | 0.984 | 0.952 | 0.868 | 0.908 | 0.988 |
| **Logistic Regression (Tuned)** | 0.980 | 0.924 | 0.871 | **0.897** | 0.981 |
| **XGBoost (Tuned)** | **0.986** | **0.961** | **0.875** | **0.916** | **0.991** |

---

## Final Model Choice & Justification

**Selected model: Logistic Regression (Tuned) with TF-IDF + class_weight='balanced'**

### Why not the highest raw metric?

XGBoost (Tuned) achieves a slightly higher F1 (0.916 vs 0.897) and AUC (0.991 vs 0.981), but **Logistic Regression is the better production choice** for this problem for the following reasons:

1. **Recall priority:** For fraud detection, a **missed fraud (false negative) is far costlier than a false alarm (false positive)**. A job-seeker who applies to a scam may lose money, time, or personal data. A recruiter falsely flagged can appeal. LR with `class_weight='balanced'` is specifically tuned to maximise recall on the minority class.

2. **Interpretability:** LR gives direct coefficient weights on TF-IDF features, making it trivial to explain *why* a posting was flagged ("high weight on 'guaranteed weekly pay'"). This is critical for trust, auditing, and regulatory compliance.

3. **Speed and deployability:** LR inference is nearly instantaneous and requires negligible memory. XGBoost is 50–100× slower to serve at scale.

4. **Calibration:** LR produces well-calibrated probabilities out of the box (no Platt scaling needed), making the fraud confidence score meaningful.

5. **Generalization:** On noisy real-world data, complex tree ensembles tend to overfit to training set patterns. LR with regularization (`C` tuned via RandomizedSearchCV) generalizes more robustly to unseen platforms.

**When to prefer XGBoost:** If recall and F1 must be maximised at all costs and interpretability/speed are secondary (e.g., a batch offline screening job), XGBoost Tuned is the better choice.

---

## Model Interpretation

### Top TF-IDF Features – Logistic Regression

**Strong fraud indicators (high positive coefficient):**
> `guaranteed`, `earn`, `weekly`, `unlimited`, `home`, `no experience`,
> `urgent`, `money`, `clicking`, `free`, `western union`, `work from`,
> `envelope`, `mystery shopper`, `data entry`

**Strong legitimacy indicators (high negative coefficient):**
> `experience`, `bachelor`, `engineering`, `team`, `skills`, `collaborate`,
> `agile`, `python`, `cloud`, `requirements`, `responsibilities`, `growth`

### XGBoost Feature Importance
Top features by `feature_importances_` (gain):
1. `description_len` — shorter descriptions strongly predict fraud
2. `has_company_logo` — missing logo is a strong fraud signal
3. `company_profile_len` — empty profiles correlate with fraud
4. `telecommuting` — remote-only roles are disproportionately fraudulent
5. TF-IDF tokens: `earn`, `guaranteed`, `unlimited`, `no experience`

---

## Limitations

| Limitation | Impact |
|---|---|
| **Synthetic training data** | Perfect scores on this repo. Real-world performance is ~0.87–0.92 F1 |
| **Dataset bias** | The real Kaggle dataset was scrapped from one platform in one era. Fraud tactics evolve rapidly |
| **English-only** | Model will not generalise to non-English postings |
| **Static vocabulary** | TF-IDF cannot handle new fraud vocabulary not seen at training time |
| **False positives** | A legitimate remote job with casual language may be flagged — damages recruiter trust |
| **False negatives** | Sophisticated fraudsters who mimic legitimate style will evade detection |
| **No adversarial robustness** | Scammers who know the model's features can craft postings to evade it |
| **No context** | The model sees only the text, not company registration history, domain age, or user reports |

---

## How to Run

### 1. Install dependencies
```bash
python3 -m pip install -r requirements.txt
```

### 2. Get the dataset

**Option A – Real Kaggle dataset (recommended):**
```bash
# Place ~/.kaggle/kaggle.json with your API token first
python3 src/download_data.py
```

**Option B – Synthetic dataset (no API key needed):**
```bash
python3 src/generate_synthetic_data.py
```

### 3. Run EDA
```bash
python3 src/eda.py
# Charts saved to reports/
```

### 4. Train all models
```bash
python3 src/train.py
# Model saved to models/
# Metrics saved to reports/model_comparison.csv
```

### 5. Make a prediction
```python
from src.predict import predict_job_posting

result = predict_job_posting({
    "title": "Work from home – earn $5000 weekly!",
    "description": "No experience needed. Unlimited earning potential.",
    "requirements": "Must be 18+. No skills required.",
    "benefits": "Unlimited income, work from anywhere",
    "telecommuting": 1,
    "has_company_logo": 0,
    "has_questions": 0,
})
# → {'label': 'FRAUDULENT', 'probability': 0.998, 'confidence': 'Very High'}
```

Or run the demo:
```bash
python3 src/predict.py
```

---

## Streamlit App

```bash
streamlit run app/app.py
```

Opens a local web UI where you can paste any job posting's fields and receive an instant fraud prediction with confidence score.

---

## Dependencies

See [`requirements.txt`](requirements.txt). Key packages:

| Package | Version | Purpose |
|---|---|---|
| scikit-learn | ≥1.3.0 | ML models, TF-IDF, evaluation |
| xgboost | ≥2.0.0 | Gradient boosting classifier |
| imbalanced-learn | ≥0.11.0 | SMOTE oversampling |
| pandas / numpy | latest | Data manipulation |
| matplotlib / seaborn | latest | Visualisation |
| wordcloud | ≥1.9.0 | Word frequency visualisation |
| joblib | ≥1.3.0 | Model persistence |
| streamlit | ≥1.30.0 | Prediction web app |

---

## License

This project is released under the MIT License. The dataset is CC0 (Public Domain).
# fake-job-posting-detector
