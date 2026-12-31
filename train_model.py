"""Train and package Credit Card Fraud Detection models without modifying the original notebook.

Reproduces the undersampling + Logistic Regression workflow from
CREDIT_CARD_FRAUD_DETECTION.ipynb, adds a scaled Logistic Regression (fixes the
notebook's ConvergenceWarning) and a Random Forest benchmark, and exports
lightweight artifacts into models/ for instant app startup and deployment.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
CACHE_DIR = BASE_DIR / ".cache"
MODELS_DIR = BASE_DIR / "models"


def load_dataset() -> pd.DataFrame:
    """Load creditcard.csv from disk, or download OpenML data_id=1597 if missing."""
    if not DATA_PATH.exists():
        from sklearn.datasets import fetch_openml

        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print("Local dataset not found; fetching OpenML creditcard (data_id=1597)...")
        bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto", data_home=str(CACHE_DIR))
        df = bunch.frame.copy()
        df.to_csv(DATA_PATH, index=False)
        print(f"Saved dataset to {DATA_PATH}")
    else:
        print(f"Loading dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)

    if "Class" not in df.columns:
        raise ValueError(f"Expected 'Class' column, found: {list(df.columns)}")

    df = df.dropna().copy()
    df["Class"] = df["Class"].astype(str).str.strip().astype(float).astype(int)

    v_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns]
    ordered = (
        [c for c in ["Time"] if c in df.columns]
        + v_cols
        + [c for c in ["Amount"] if c in df.columns]
        + ["Class"]
    )
    remaining = [c for c in df.columns if c not in ordered]
    df = df[ordered + remaining]

    for col in df.columns:
        if col != "Class":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    return df


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def evaluate_model(model, X_train, Y_train, X_test, Y_test, X_real, Y_real) -> dict:
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(Y_test, test_prob)
    roc_fpr, roc_tpr = downsample_curve(fpr, tpr)

    prec_c, rec_c, _ = precision_recall_curve(Y_test, test_prob)
    pr_rec, pr_prec = downsample_curve(rec_c[::-1], prec_c[::-1])

    cm_bal = confusion_matrix(Y_test, test_pred).tolist()

    real_pred = model.predict(X_real)
    real_prob = model.predict_proba(X_real)[:, 1]
    cm_real = confusion_matrix(Y_real, real_pred).tolist()

    return {
        "train_accuracy": round(float(accuracy_score(Y_train, train_pred)), 4),
        "test_accuracy": round(float(accuracy_score(Y_test, test_pred)), 4),
        "precision": round(float(precision_score(Y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(Y_test, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(Y_test, test_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(Y_test, test_prob)), 4),
        "pr_auc": round(float(average_precision_score(Y_test, test_prob)), 4),
        "confusion_matrix": cm_bal,
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr},
        "pr_curve": {"recall": pr_rec, "precision": pr_prec},
        "imbalanced_eval": {
            "total_rows": int(len(Y_real)),
            "fraud_rows": int(Y_real.sum()),
            "legit_rows": int((Y_real == 0).sum()),
            "accuracy": round(float(accuracy_score(Y_real, real_pred)), 4),
            "precision": round(float(precision_score(Y_real, real_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(Y_real, real_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(Y_real, real_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(Y_real, real_prob)), 4),
            "confusion_matrix": cm_real,
        },
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    total_rows = int(len(df))
    legit = df[df["Class"] == 0]
    fraud = df[df["Class"] == 1]
    feature_names = [c for c in df.columns if c != "Class"]

    print(f"Dataset shape: {df.shape} | Legit: {len(legit)} | Fraud: {len(fraud)}")
    print(f"Features ({len(feature_names)}): {feature_names}")

    # Match the notebook's under-sampling approach (492 legit + fraud)
    n_legit_sample = min(492, len(legit))
    legit_sample = legit.sample(n=n_legit_sample, random_state=2)
    new_dataset = pd.concat([legit_sample, fraud], axis=0).reset_index(drop=True)

    X = new_dataset[feature_names]
    Y = new_dataset["Class"]

    # Match notebook split: test_size=0.2, stratify=Y, random_state=2
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, stratify=Y, random_state=2
    )

    # Realistic imbalanced holdout: unseen legitimate transactions + test fraud transactions
    unseen_legit = legit.drop(index=legit_sample.index)
    real_legit_eval = unseen_legit.sample(n=min(50000, len(unseen_legit)), random_state=42)
    test_fraud_df = new_dataset.loc[X_test.index][Y_test == 1]
    real_eval_df = pd.concat([real_legit_eval, test_fraud_df], axis=0)
    X_real = real_eval_df[feature_names]
    Y_real = real_eval_df["Class"]

    models = {
        "Scaled Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=2)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=2, random_state=2, n_jobs=-1
        ),
        "Notebook Baseline (Raw LR)": LogisticRegression(max_iter=100, random_state=2),
    }

    metrics_by_model: dict[str, dict] = {}
    feature_importance: dict[str, list[dict]] = {}

    for name, mdl in models.items():
        print(f"Training {name}...")
        mdl.fit(X_train, Y_train)
        metrics_by_model[name] = evaluate_model(mdl, X_train, Y_train, X_test, Y_test, X_real, Y_real)
        m = metrics_by_model[name]
        print(
            f"  Balanced Test -> Acc: {m['test_accuracy']:.4f} | Prec: {m['precision']:.4f} "
            f"| Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | ROC-AUC: {m['roc_auc']:.4f}"
        )

        if isinstance(mdl, Pipeline):
            coefs = mdl.named_steps["clf"].coef_[0]
            items = [
                {"feature": f, "importance": round(float(abs(c)), 5), "signed": round(float(c), 5)}
                for f, c in zip(feature_names, coefs)
            ]
        elif hasattr(mdl, "feature_importances_"):
            imps = mdl.feature_importances_
            items = [
                {"feature": f, "importance": round(float(v), 5), "signed": round(float(v), 5)}
                for f, v in zip(feature_names, imps)
            ]
        else:
            coefs = mdl.coef_[0]
            items = [
                {"feature": f, "importance": round(float(abs(c)), 5), "signed": round(float(c), 5)}
                for f, c in zip(feature_names, coefs)
            ]
        items.sort(key=lambda d: d["importance"], reverse=True)
        feature_importance[name] = items

    default_model = max(
        ["Scaled Logistic Regression", "Random Forest"],
        key=lambda k: (metrics_by_model[k]["f1"], metrics_by_model[k]["roc_auc"]),
    )

    feature_stats = {}
    for col in feature_names:
        s_all = new_dataset[col]
        s_legit = legit_sample[col]
        s_fraud = fraud[col]
        feature_stats[col] = {
            "min": round(float(s_all.min()), 4),
            "max": round(float(s_all.max()), 4),
            "p05": round(float(s_all.quantile(0.05)), 4),
            "p95": round(float(s_all.quantile(0.95)), 4),
            "median": round(float(s_all.median()), 4),
            "mean": round(float(s_all.mean()), 4),
            "std": round(float(s_all.std()), 4),
            "legit_mean": round(float(s_legit.mean()), 4),
            "fraud_mean": round(float(s_fraud.mean()), 4),
        }

    dataset_summary = {
        "source": "OpenML Credit Card Fraud Detection (data_id=1597)",
        "total_rows": total_rows,
        "legit_rows": int(len(legit)),
        "fraud_rows": int(len(fraud)),
        "fraud_rate_pct": round(float(len(fraud) / total_rows * 100), 4),
        "undersampled_rows": int(len(new_dataset)),
        "undersampled_legit": int(len(legit_sample)),
        "undersampled_fraud": int(len(fraud)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_features": len(feature_names),
        "has_time_column": "Time" in feature_names,
        "legit_amount_stats": {
            "mean": round(float(legit["Amount"].mean()), 2),
            "median": round(float(legit["Amount"].median()), 2),
            "std": round(float(legit["Amount"].std()), 2),
            "max": round(float(legit["Amount"].max()), 2),
            "p75": round(float(legit["Amount"].quantile(0.75)), 2),
        },
        "fraud_amount_stats": {
            "mean": round(float(fraud["Amount"].mean()), 2),
            "median": round(float(fraud["Amount"].median()), 2),
            "std": round(float(fraud["Amount"].std()), 2),
            "max": round(float(fraud["Amount"].max()), 2),
            "p75": round(float(fraud["Amount"].quantile(0.75)), 2),
        },
    }

    bundle = {
        "models": models,
        "feature_names": feature_names,
        "default_model": default_model,
        "feature_stats": feature_stats,
        "feature_importance": feature_importance,
    }
    joblib.dump(bundle, MODELS_DIR / "fraud_model.joblib", compress=3)

    metrics_payload = {
        "default_model": default_model,
        "feature_names": feature_names,
        "dataset": dataset_summary,
        "models": metrics_by_model,
        "feature_importance": feature_importance,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    new_dataset.to_csv(MODELS_DIR / "sample_transactions.csv", index=False)

    print(f"\nDefault model selected: {default_model}")
    print(f"Saved artifacts to {MODELS_DIR}:")
    for p in sorted(MODELS_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

