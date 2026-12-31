# Credit Card Fraud Detection

This project detects fraudulent credit card transactions using Machine Learning.
It solves a real-world problem where fraud cases are very rare compared to normal transactions.

This repository includes:
- The original Google Colab notebook ([`CREDIT_CARD_FRAUD_DETECTION.ipynb`](CREDIT_CARD_FRAUD_DETECTION.ipynb) — **untouched**)
- A full interactive **Streamlit web application** (`app.py`) ready to run locally or deploy on **Streamlit Community Cloud** / **Render** (no Docker required)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tAl0hfmUJyDrwR4X883ouTNABMX3IKXa)

---

## Interactive Web App Features

- **Single Transaction Check** — Load one-click sample transactions (legit / fraud / random), adjust key PCA features or all 29 inputs, view a live risk probability gauge, compare verdicts across all 3 models, and inspect feature-level risk drivers.
- **Batch CSV Screening** — Upload any CSV of transactions (`V1`–`V28`, `Amount`; optional `Time` ignored, optional `Class` scored automatically), inspect probability distributions, filter flagged fraud rows, and download results.
- **Model Performance** — Side-by-side evaluation of:
  - **Scaled Logistic Regression (Default)** (`StandardScaler` + `LogisticRegression` — resolves the notebook's `ConvergenceWarning`)
  - **Random Forest** (nonlinear ensemble benchmark)
  - **Notebook Baseline (Raw LR)** (mirrors the original notebook)
  - Includes ROC curves, Precision–Recall curves, confusion matrices on both balanced and realistic imbalanced (~0.2% fraud) holdouts, and top feature importance charts.
- **Dataset Insights** — Interactive Plotly upgrades of the notebook's EDA (class imbalance donut, amount histogram on log scale, box plot, and mean PCA profiles).

---

## Model Results (OpenML `creditcard`, `data_id=1597`)

Trained on the balanced under-sampled split (`492` legitimate + `492` fraud = `984` rows, 80/20 stratified split, `random_state=2`):

| Model | Bal. Acc | Bal. Precision | Bal. Recall | Bal. F1 | ROC-AUC | Imbal. Acc | Imbal. Recall | Imbal. Prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Scaled Logistic Regression (Default)** | 93.40% | 96.70% | 89.80% | 0.9312 | 0.9769 | 97.33% | 89.80% | 6.21% |
| Random Forest | 92.89% | 98.84% | 86.73% | 0.9239 | 0.9756 | 97.39% | 86.73% | 6.16% |
| Notebook Baseline (Raw LR) | 92.89% | 96.67% | 88.78% | 0.9255 | 0.9744 | 96.42% | 88.78% | 4.65% |

> Recall is given higher importance because missing fraud cases can cause financial loss.

---

## Project Structure

```
CREDIT_CARD_FRAUD_DETECTION/
├── CREDIT_CARD_FRAUD_DETECTION.ipynb   # Original notebook (untouched)
├── app.py                              # Streamlit dashboard application
├── train_model.py                      # Fetches OpenML dataset & exports models/
├── requirements.txt                    # Python dependencies
├── render.yaml                         # One-click Render Blueprint config
├── .streamlit/
│   └── config.toml                     # Dark fintech theme & server settings
└── models/
    ├── fraud_model.joblib              # Trained model bundle (245.5 KB)
    ├── metrics.json                    # Precomputed evaluation metrics & curves (29.6 KB)
    └── sample_transactions.csv         # Compact balanced sample (984 rows, 496.7 KB)
```

---

## Run Locally

```bash
git clone https://github.com/Sangeethabarla/CREDIT_CARD_FRAUD_DETECTION.git
cd CREDIT_CARD_FRAUD_DETECTION
pip install -r requirements.txt
streamlit run app.py
```

The app starts immediately using the pre-trained artifacts in `models/`. To retrain from scratch (fetches OpenML `creditcard`, `data_id=1597`):

```bash
python train_model.py
```

---

## Deploy (No Docker Needed)

### Option 1: Streamlit Community Cloud (Recommended, Free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → select `Sangeethabarla/CREDIT_CARD_FRAUD_DETECTION`, branch `master`, and main file path `app.py`.
3. Click **Deploy** — live in ~1–2 minutes.

### Option 2: Render (Free Python Web Service)

1. Go to [render.com](https://render.com) → **New +** → **Blueprint** (auto-detects `render.yaml`) or **Web Service**:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`
2. Deploy — Render provides a public `https://*.onrender.com` URL.

---

## Dataset Source

- Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- OpenML (`data_id=1597`): 284,807 anonymized credit card transactions (`0` = Legitimate, `1` = Fraudulent)

---

## Author

Sangeetha Barla — Aspiring Software Engineer | Machine Learning Enthusiast
