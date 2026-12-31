"""Streamlit UI for Credit Card Fraud Detection.

Uses the trained model bundle and summary metrics produced by train_model.py,
leaving the original CREDIT_CARD_FRAUD_DETECTION.ipynb completely untouched.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
SAMPLE_PATH = MODELS_DIR / "sample_transactions.csv"

# Theme palette
BG_CARD = "#131C31"
BORDER = "rgba(148, 163, 184, 0.16)"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_TEAL = "#00D4AA"
ACCENT_BLUE = "#38BDF8"
ACCENT_AMBER = "#F59E0B"
ACCENT_ROSE = "#F43F5E"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"

MODEL_COLORS = {
    "Scaled Logistic Regression": ACCENT_TEAL,
    "Random Forest": ACCENT_BLUE,
    "Notebook Baseline (Raw LR)": ACCENT_AMBER,
}

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
            .block-container {{
                padding-top: 1.4rem;
                padding-bottom: 2.5rem;
                max-width: 1280px;
            }}
            .hero-card {{
                background: linear-gradient(135deg, #131C31 0%, #0F2938 60%, #0B1120 100%);
                border: 1px solid {BORDER};
                border-radius: 16px;
                padding: 1.5rem 1.8rem;
                margin-bottom: 1.2rem;
            }}
            .hero-badge {{
                display: inline-block;
                background: rgba(0, 212, 170, 0.14);
                color: {ACCENT_TEAL};
                border: 1px solid rgba(0, 212, 170, 0.35);
                border-radius: 999px;
                padding: 0.22rem 0.75rem;
                font-size: 0.76rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                margin-bottom: 0.65rem;
            }}
            .hero-title {{
                font-size: 1.9rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.35rem 0;
                line-height: 1.2;
            }}
            .hero-sub {{
                color: {TEXT_MUTED};
                font-size: 0.96rem;
                margin: 0;
                line-height: 1.5;
            }}
            .kpi-card {{
                background: {BG_CARD};
                border: 1px solid {BORDER};
                border-radius: 12px;
                padding: 1rem 1.1rem;
                height: 100%;
            }}
            .kpi-label {{
                color: {TEXT_MUTED};
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.3rem;
            }}
            .kpi-value {{
                color: {TEXT_PRIMARY};
                font-size: 1.45rem;
                font-weight: 700;
                line-height: 1.2;
            }}
            .kpi-delta {{
                color: {ACCENT_TEAL};
                font-size: 0.8rem;
                margin-top: 0.25rem;
            }}
            .verdict-card {{
                border-radius: 14px;
                padding: 1.15rem 1.35rem;
                border: 1px solid {BORDER};
                margin-bottom: 0.9rem;
            }}
            .verdict-low {{
                background: linear-gradient(135deg, rgba(0, 212, 170, 0.14), rgba(19, 28, 49, 0.95));
                border-color: rgba(0, 212, 170, 0.42);
            }}
            .verdict-med {{
                background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(19, 28, 49, 0.95));
                border-color: rgba(245, 158, 11, 0.45);
            }}
            .verdict-high {{
                background: linear-gradient(135deg, rgba(244, 63, 94, 0.18), rgba(19, 28, 49, 0.95));
                border-color: rgba(244, 63, 94, 0.48);
            }}
            .verdict-title {{
                font-size: 1.25rem;
                font-weight: 700;
                margin: 0 0 0.2rem 0;
                color: {TEXT_PRIMARY};
            }}
            .verdict-desc {{
                font-size: 0.9rem;
                margin: 0;
                color: #CBD5E1;
            }}
            .section-note {{
                background: rgba(56, 189, 248, 0.08);
                border-left: 3px solid {ACCENT_BLUE};
                border-radius: 0 8px 8px 0;
                padding: 0.7rem 1rem;
                color: #CBD5E1;
                font-size: 0.88rem;
                margin: 0.7rem 0 1rem 0;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                border-bottom: 1px solid {BORDER};
            }}
            .stTabs [data-baseweb="tab"] {{
                background: transparent;
                border-radius: 8px 8px 0 0;
                padding: 0.6rem 1.05rem;
                color: {TEXT_MUTED};
                font-weight: 500;
            }}
            .stTabs [aria-selected="true"] {{
                color: {ACCENT_TEAL} !important;
                background: rgba(0, 212, 170, 0.08);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str = "", delta_color: str = ACCENT_TEAL) -> str:
    delta_html = f'<div class="kpi-delta" style="color:{delta_color};">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_PRIMARY, family="sans-serif", size=12),
        margin=dict(l=20, r=20, t=42, b=20),
        legend=dict(
            bgcolor="rgba(19, 28, 49, 0.7)",
            bordercolor=BORDER,
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def build_models_from_sample(sample_df: pd.DataFrame, feature_names: list[str]) -> tuple[dict, dict]:
    """Fit models in-memory on the deployed runtime to avoid sklearn pickle mismatches."""
    X = sample_df[feature_names]
    Y = sample_df["Class"].astype(int)
    X_train, _, Y_train, _ = train_test_split(
        X, Y, test_size=0.2, stratify=Y, random_state=2
    )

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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for mdl in models.values():
            mdl.fit(X_train, Y_train)

    legit_sample = sample_df[sample_df["Class"] == 0]
    fraud = sample_df[sample_df["Class"] == 1]
    feature_stats = {}
    for col in feature_names:
        s_all = sample_df[col]
        feature_stats[col] = {
            "min": round(float(s_all.min()), 4),
            "max": round(float(s_all.max()), 4),
            "p05": round(float(s_all.quantile(0.05)), 4),
            "p95": round(float(s_all.quantile(0.95)), 4),
            "median": round(float(s_all.median()), 4),
            "mean": round(float(s_all.mean()), 4),
            "std": round(float(s_all.std()), 4),
            "legit_mean": round(float(legit_sample[col].mean()), 4),
            "fraud_mean": round(float(fraud[col].mean()), 4),
        }

    return models, feature_stats


@st.cache_resource(show_spinner="Initializing fraud detection models...")
def load_artifacts():
    if not METRICS_PATH.exists() or not SAMPLE_PATH.exists():
        st.error(
            "Model artifacts not found in `models/`. Run `python train_model.py` first to generate them."
        )
        st.stop()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    sample_df = pd.read_csv(SAMPLE_PATH)
    feature_names = metrics["feature_names"]
    models, feature_stats = build_models_from_sample(sample_df, feature_names)
    bundle = {
        "models": models,
        "feature_names": feature_names,
        "default_model": metrics["default_model"],
        "feature_stats": feature_stats,
        "feature_importance": metrics["feature_importance"],
    }
    return bundle, metrics, sample_df


def set_feature_values(values: dict[str, float], label: str) -> None:
    for col, val in values.items():
        st.session_state[f"feat_{col}"] = float(val)
    st.session_state["active_preset"] = label


def initialize_state(feature_names: list[str], feature_stats: dict) -> None:
    if "active_preset" not in st.session_state:
        defaults = {col: feature_stats[col]["median"] for col in feature_names}
        set_feature_values(defaults, "Median Baseline")


def build_risk_gauge(prob: float, threshold: float) -> go.Figure:
    pct = prob * 100
    thresh_pct = threshold * 100
    bar_color = ACCENT_ROSE if prob >= threshold else (ACCENT_AMBER if prob >= threshold * 0.6 else ACCENT_TEAL)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36, "color": TEXT_PRIMARY}},
            title={"text": "Fraud Risk Probability", "font": {"size": 14, "color": TEXT_MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": TEXT_MUTED},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": "#0B1120",
                "borderwidth": 1,
                "bordercolor": BORDER,
                "steps": [
                    {"range": [0, max(1, thresh_pct * 0.6)], "color": "rgba(0, 212, 170, 0.14)"},
                    {"range": [max(1, thresh_pct * 0.6), thresh_pct], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [thresh_pct, 100], "color": "rgba(244, 63, 94, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_PRIMARY),
        margin=dict(l=20, r=20, t=35, b=10),
    )
    return fig


def compute_contributions(
    model_name: str,
    model,
    feature_names: list[str],
    row_values: dict[str, float],
    feature_stats: dict,
    feature_importance: dict,
) -> tuple[pd.DataFrame, str]:
    """Compute top feature drivers pushing the score toward fraud or legitimate."""
    x_df = pd.DataFrame([row_values], columns=feature_names)
    x_vec = x_df.to_numpy(dtype=float)

    if hasattr(model, "named_steps") and "scaler" in model.named_steps and "clf" in model.named_steps:
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        z = scaler.transform(x_df)[0]
        contrib = z * clf.coef_[0]
        df_c = pd.DataFrame(
            {
                "Feature": feature_names,
                "Contribution": contrib,
                "Value": [row_values[f] for f in feature_names],
            }
        )
        subtitle = "Exact standardized log-odds contribution (positive pushes toward Fraud)."
    elif model_name == "Notebook Baseline (Raw LR)" and hasattr(model, "coef_"):
        means = np.array([feature_stats[f]["mean"] for f in feature_names])
        contrib = (x_vec[0] - means) * model.coef_[0]
        df_c = pd.DataFrame(
            {
                "Feature": feature_names,
                "Contribution": contrib,
                "Value": [row_values[f] for f in feature_names],
            }
        )
        subtitle = "Centered log-odds contribution relative to training mean."
    else:
        # Random Forest: show importance-weighted shift toward fraud class mean
        imp_map = {d["feature"]: d["importance"] for d in feature_importance[model_name]}
        rows = []
        for f in feature_names:
            st_f = feature_stats[f]
            span = max(st_f["std"], 1e-6)
            direction = np.sign(st_f["fraud_mean"] - st_f["legit_mean"])
            shift = (row_values[f] - st_f["legit_mean"]) / span
            score = shift * direction * imp_map.get(f, 0.0)
            rows.append({"Feature": f, "Contribution": float(score), "Value": row_values[f]})
        df_c = pd.DataFrame(rows)
        subtitle = "Importance-weighted directional drift vs. legitimate average (positive leans Fraud)."

    df_c["Abs"] = df_c["Contribution"].abs()
    df_c = df_c.sort_values("Abs", ascending=False).head(10).sort_values("Contribution")
    return df_c, subtitle


def main() -> None:
    inject_css()
    bundle, metrics, sample_df = load_artifacts()

    models = bundle["models"]
    feature_names: list[str] = bundle["feature_names"]
    feature_stats: dict = bundle["feature_stats"]
    feature_importance: dict = bundle["feature_importance"]
    default_model: str = bundle["default_model"]
    dataset_info: dict = metrics["dataset"]

    initialize_state(feature_names, feature_stats)

    # Sidebar controls
    with st.sidebar:
        st.markdown("## 🛡️ ShieldGuard")
        st.caption("Credit Card Fraud Detection Dashboard")
        st.divider()

        model_options = list(models.keys())
        default_idx = model_options.index(default_model) if default_model in model_options else 0
        selected_model_name = st.selectbox(
            "Detection Model",
            options=model_options,
            index=default_idx,
            help="Scaled Logistic Regression fixes the notebook's ConvergenceWarning. Random Forest is a nonlinear benchmark.",
        )
        selected_model = models[selected_model_name]
        sel_metrics = metrics["models"][selected_model_name]

        threshold = st.slider(
            "Fraud Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Lower threshold catches more fraud (higher recall) but may raise false alarms.",
        )

        st.divider()
        st.markdown("##### Selected Model Snapshot")
        st.markdown(
            f"- **Balanced Test Accuracy:** `{sel_metrics['test_accuracy'] * 100:.2f}%`\n"
            f"- **Recall (Fraud Caught):** `{sel_metrics['recall'] * 100:.2f}%`\n"
            f"- **Precision:** `{sel_metrics['precision'] * 100:.2f}%`\n"
            f"- **ROC-AUC:** `{sel_metrics['roc_auc']:.4f}`"
        )

        st.divider()
        st.caption(
            f"Original notebook preserved untouched.\n\n"
            f"Trained on OpenML ID `1597` ({dataset_info['total_rows']:,} transactions, "
            f"{dataset_info['fraud_rows']:,} frauds → balanced {dataset_info['undersampled_rows']:,}-row sample)."
        )

    # Hero header
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Real-Time ML Scoring • Live Dashboard</div>
            <h1 class="hero-title">Credit Card Fraud Detection</h1>
            <p class="hero-sub">
                Screen single transactions or batch CSV uploads, compare Logistic Regression and Random Forest
                models trained with the notebook's under-sampling pipeline, and inspect feature-level risk drivers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi(
                "Dataset Transactions",
                f"{dataset_info['total_rows']:,}",
                f"{dataset_info['fraud_rows']:,} confirmed frauds ({dataset_info['fraud_rate_pct']:.3f}%)",
                ACCENT_BLUE,
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi(
                "Active Model Accuracy",
                f"{sel_metrics['test_accuracy'] * 100:.2f}%",
                f"Train: {sel_metrics['train_accuracy'] * 100:.2f}% (balanced test)",
                ACCENT_TEAL,
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi(
                "Fraud Recall",
                f"{sel_metrics['recall'] * 100:.2f}%",
                f"F1 Score: {sel_metrics['f1']:.4f}",
                ACCENT_TEAL,
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi(
                "ROC-AUC Score",
                f"{sel_metrics['roc_auc']:.4f}",
                f"PR-AUC: {sel_metrics['pr_auc']:.4f}",
                ACCENT_BLUE,
            ),
            unsafe_allow_html=True,
        )

    st.write("")

    tab_predict, tab_batch, tab_perf, tab_eda = st.tabs(
        [
            "🔍 Single Transaction Check",
            "📂 Batch CSV Screening",
            "📊 Model Performance",
            "🧭 Dataset Insights",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: SINGLE TRANSACTION CHECK
    # -------------------------------------------------------------------------
    with tab_predict:
        legit_rows = sample_df[sample_df["Class"] == 0]
        fraud_rows = sample_df[sample_df["Class"] == 1]

        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.4])
        with p_col1:
            if st.button("Load Legit Sample", width="stretch"):
                row = legit_rows.sample(1).iloc[0]
                set_feature_values({f: row[f] for f in feature_names}, "Legit Sample (Actual Class: 0)")
                st.rerun()
        with p_col2:
            if st.button("Load Fraud Sample", width="stretch", type="primary"):
                row = fraud_rows.sample(1).iloc[0]
                set_feature_values({f: row[f] for f in feature_names}, "Fraud Sample (Actual Class: 1)")
                st.rerun()
        with p_col3:
            if st.button("Random Sample", width="stretch"):
                row = sample_df.sample(1).iloc[0]
                lbl = "Fraud" if int(row["Class"]) == 1 else "Legit"
                set_feature_values({f: row[f] for f in feature_names}, f"Random Sample (Actual: {lbl})")
                st.rerun()
        with p_col4:
            if st.button("Reset to Median", width="stretch"):
                set_feature_values({f: feature_stats[f]["median"] for f in feature_names}, "Median Baseline")
                st.rerun()
        with p_col5:
            st.caption(f"Loaded preset:\n**{st.session_state['active_preset']}**")

        st.write("")
        left_col, right_col = st.columns([1.15, 1.0], gap="large")

        with left_col:
            st.subheader("Transaction Features")
            # Highlight Amount + top 8 most influential features for the selected model
            top_feats = [d["feature"] for d in feature_importance[selected_model_name] if d["feature"] != "Amount"][:8]
            quick_feats = ["Amount"] + top_feats

            st.caption(
                f"Showing **Amount** and the top **{len(top_feats)}** drivers for *{selected_model_name}*."
            )
            grid_cols = st.columns(3)
            for idx, feat in enumerate(quick_feats):
                with grid_cols[idx % 3]:
                    if feat == "Amount":
                        st.number_input(
                            "Amount ($)",
                            min_value=0.0,
                            max_value=50000.0,
                            step=10.0,
                            format="%.2f",
                            key=f"feat_{feat}",
                        )
                    else:
                        st.number_input(
                            feat,
                            min_value=-100.0,
                            max_value=100.0,
                            step=0.1,
                            format="%.4f",
                            key=f"feat_{feat}",
                        )

            other_feats = [f for f in feature_names if f not in quick_feats]
            with st.expander(f"Edit remaining {len(other_feats)} PCA features"):
                exp_cols = st.columns(4)
                for idx, feat in enumerate(other_feats):
                    with exp_cols[idx % 4]:
                        st.number_input(
                            feat,
                            min_value=-100.0,
                            max_value=100.0,
                            step=0.1,
                            format="%.4f",
                            key=f"feat_{feat}",
                        )

        row_values = {f: float(st.session_state[f"feat_{f}"]) for f in feature_names}
        input_df = pd.DataFrame([row_values], columns=feature_names)
        fraud_prob = float(selected_model.predict_proba(input_df)[0, 1])
        is_fraud = fraud_prob >= threshold

        with right_col:
            st.subheader("Live Risk Assessment")
            if is_fraud:
                verdict_cls = "verdict-high"
                verdict_title = "🚨 HIGH RISK — Fraudulent"
                verdict_desc = (
                    f"Risk score ({fraud_prob * 100:.1f}%) meets or exceeds your "
                    f"{threshold * 100:.0f}% threshold. Recommend blocking or triggering step-up verification."
                )
            elif fraud_prob >= threshold * 0.6:
                verdict_cls = "verdict-med"
                verdict_title = "⚠️ ELEVATED RISK — Review"
                verdict_desc = (
                    f"Risk score ({fraud_prob * 100:.1f}%) is below the {threshold * 100:.0f}% threshold "
                    f"but shows noticeable anomaly signals. Consider secondary verification."
                )
            else:
                verdict_cls = "verdict-low"
                verdict_title = "✅ LOW RISK — Legitimate"
                verdict_desc = (
                    f"Risk score ({fraud_prob * 100:.1f}%) is well below your "
                    f"{threshold * 100:.0f}% threshold. Transaction aligns with normal card activity."
                )

            st.markdown(
                f'<div class="verdict-card {verdict_cls}">'
                f'<div class="verdict-title">{verdict_title}</div>'
                f'<p class="verdict-desc">{verdict_desc}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )

            st.plotly_chart(build_risk_gauge(fraud_prob, threshold), width="stretch")

            m1, m2, m3 = st.columns(3)
            m1.metric("Amount", f"${row_values.get('Amount', 0.0):,.2f}")
            m2.metric("Fraud Prob.", f"{fraud_prob * 100:.2f}%")
            m3.metric("Threshold", f"{threshold * 100:.0f}%")

            # Consensus across all 3 models
            with st.expander("Compare verdict across all 3 models"):
                consensus_rows = []
                for mname, mdl in models.items():
                    p = float(mdl.predict_proba(input_df)[0, 1])
                    consensus_rows.append(
                        {
                            "Model": mname,
                            "Fraud Probability": f"{p * 100:.2f}%",
                            "Prediction": "Fraud" if p >= threshold else "Legit",
                        }
                    )
                st.dataframe(pd.DataFrame(consensus_rows), hide_index=True, width="stretch")

        # Feature contribution explanation chart
        st.divider()
        st.subheader("Why This Prediction?")
        contrib_df, contrib_sub = compute_contributions(
            selected_model_name, selected_model, feature_names, row_values, feature_stats, feature_importance
        )
        st.caption(contrib_sub)
        contrib_df["Color"] = np.where(contrib_df["Contribution"] >= 0, "Pushes Fraud", "Pushes Legit")
        fig_c = px.bar(
            contrib_df,
            x="Contribution",
            y="Feature",
            color="Color",
            orientation="h",
            color_discrete_map={"Pushes Fraud": ACCENT_ROSE, "Pushes Legit": ACCENT_TEAL},
            hover_data={"Value": ":.4f", "Contribution": ":.4f"},
            title=f"Top Feature Drivers ({selected_model_name})",
        )
        fig_c.update_layout(yaxis_title="", xaxis_title="Risk Contribution")
        st.plotly_chart(style_plotly(fig_c, height=340), width="stretch")

    # -------------------------------------------------------------------------
    # TAB 2: BATCH CSV SCREENING
    # -------------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Transaction Screening")
        st.write(
            "Upload a CSV containing transaction features (`V1`–`V28` and `Amount`). "
            "Extra columns like `Time` are ignored automatically, and if `Class` is present, "
            "evaluation metrics are calculated on your upload."
        )

        dl_col, up_col = st.columns([1, 2])
        with dl_col:
            template_df = sample_df.sample(n=min(60, len(sample_df)), random_state=7).reset_index(drop=True)
            st.download_button(
                "⬇️ Download Sample CSV (60 rows)",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_credit_card_transactions.csv",
                mime="text/csv",
                width="stretch",
            )
            use_demo = st.button("Use Built-in 60-Row Sample", width="stretch")

        with up_col:
            uploaded = st.file_uploader("Upload transactions CSV", type=["csv"], label_visibility="collapsed")

        batch_df = None
        source_label = ""
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                source_label = uploaded.name
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
        elif use_demo or st.session_state.get("batch_demo_active"):
            st.session_state["batch_demo_active"] = True
            batch_df = template_df.copy()
            source_label = "Built-in 60-Row Balanced Sample"

        if batch_df is not None:
            missing_cols = [c for c in feature_names if c not in batch_df.columns]
            if missing_cols:
                st.error(
                    f"Missing required feature columns ({len(missing_cols)}): "
                    f"`{', '.join(missing_cols[:10])}`"
                    + (" ..." if len(missing_cols) > 10 else "")
                )
            else:
                work_X = batch_df[feature_names].apply(pd.to_numeric, errors="coerce")
                valid_mask = ~work_X.isna().any(axis=1)
                dropped = int((~valid_mask).sum())
                if dropped > 0:
                    st.warning(f"Skipped {dropped} row(s) with missing or non-numeric feature values.")

                work_X = work_X[valid_mask].copy()
                out_df = batch_df.loc[valid_mask].copy().reset_index(drop=True)

                probs = selected_model.predict_proba(work_X)[:, 1]
                preds = (probs >= threshold).astype(int)
                out_df.insert(0, "Prediction", np.where(preds == 1, "Fraud", "Legit"))
                out_df.insert(1, "Fraud_Probability", np.round(probs * 100, 2))

                n_total = len(out_df)
                n_flagged = int(preds.sum())
                amt_flagged = float(out_df.loc[preds == 1, "Amount"].sum()) if "Amount" in out_df.columns else 0.0

                st.success(f"Screened **{n_total:,}** transactions from *{source_label}* using **{selected_model_name}**.")

                b1, b2, b3, b4 = st.columns(4)
                b1.markdown(render_kpi("Scanned", f"{n_total:,}", "valid rows", ACCENT_BLUE), unsafe_allow_html=True)
                b2.markdown(
                    render_kpi(
                        "Flagged Fraud",
                        f"{n_flagged:,}",
                        f"{(n_flagged / n_total * 100) if n_total else 0:.2f}% of batch",
                        ACCENT_ROSE,
                    ),
                    unsafe_allow_html=True,
                )
                b3.markdown(
                    render_kpi("Cleared Legit", f"{n_total - n_flagged:,}", f"threshold: {threshold:.2f}", ACCENT_TEAL),
                    unsafe_allow_html=True,
                )
                b4.markdown(
                    render_kpi("Flagged Amount", f"${amt_flagged:,.2f}", "total at-risk volume", ACCENT_AMBER),
                    unsafe_allow_html=True,
                )

                # If ground truth Class is included, show batch accuracy/precision/recall/F1
                if "Class" in batch_df.columns:
                    y_true = pd.to_numeric(out_df["Class"], errors="coerce")
                    if y_true.notna().all():
                        yt = y_true.astype(int).values
                        st.markdown(
                            f'<div class="section-note">Ground-truth <b>Class</b> column detected — '
                            f'Batch Accuracy: <b>{accuracy_score(yt, preds) * 100:.2f}%</b> • '
                            f'Precision: <b>{precision_score(yt, preds, zero_division=0) * 100:.2f}%</b> • '
                            f'Recall: <b>{recall_score(yt, preds, zero_division=0) * 100:.2f}%</b> • '
                            f'F1: <b>{f1_score(yt, preds, zero_division=0):.4f}</b></div>',
                            unsafe_allow_html=True,
                        )

                fig_hist = px.histogram(
                    out_df,
                    x="Fraud_Probability",
                    color="Prediction",
                    nbins=25,
                    color_discrete_map={"Fraud": ACCENT_ROSE, "Legit": ACCENT_TEAL},
                    title="Predicted Fraud Probability Distribution (%)",
                )
                fig_hist.add_vline(
                    x=threshold * 100,
                    line_dash="dash",
                    line_color="#F8FAFC",
                    annotation_text=f"Threshold {threshold * 100:.0f}%",
                )
                st.plotly_chart(style_plotly(fig_hist, height=290), width="stretch")

                filter_choice = st.radio(
                    "Filter results",
                    ["All Transactions", "Flagged Fraud Only", "Legitimate Only"],
                    horizontal=True,
                )
                view_df = out_df.copy()
                if filter_choice == "Flagged Fraud Only":
                    view_df = view_df[view_df["Prediction"] == "Fraud"]
                elif filter_choice == "Legitimate Only":
                    view_df = view_df[view_df["Prediction"] == "Legit"]

                st.dataframe(view_df.sort_values("Fraud_Probability", ascending=False), width="stretch", height=340)
                st.download_button(
                    "⬇️ Download Screened Results CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_screening_results.csv",
                    mime="text/csv",
                )

    # -------------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE
    # -------------------------------------------------------------------------
    with tab_perf:
        st.subheader("Model Comparison & Evaluation")
        st.markdown(
            '<div class="section-note">'
            "<b>Why show both balanced &amp; imbalanced metrics?</b> "
            "Following the original notebook, models are trained on a balanced 1:1 under-sampled dataset "
            "(492 legit + 492 fraud). Evaluating on 50,000 unseen legitimate transactions + holdout frauds "
            "exposes the real-world precision vs. recall tradeoff at ~0.2% fraud prevalence."
            "</div>",
            unsafe_allow_html=True,
        )

        eval_mode = st.radio(
            "Evaluation split for Confusion Matrix",
            ["Balanced Holdout Test Set", "Realistic Imbalanced Holdout (~0.2% fraud)"],
            horizontal=True,
        )

        comp_rows = []
        for mname, mm in metrics["models"].items():
            im = mm["imbalanced_eval"]
            comp_rows.append(
                {
                    "Model": mname + (" ★" if mname == default_model else ""),
                    "Train Acc": f"{mm['train_accuracy'] * 100:.2f}%",
                    "Bal. Test Acc": f"{mm['test_accuracy'] * 100:.2f}%",
                    "Bal. Precision": f"{mm['precision'] * 100:.2f}%",
                    "Bal. Recall": f"{mm['recall'] * 100:.2f}%",
                    "Bal. F1": f"{mm['f1']:.4f}",
                    "ROC-AUC": f"{mm['roc_auc']:.4f}",
                    "PR-AUC": f"{mm['pr_auc']:.4f}",
                    "Imbal. Recall": f"{im['recall'] * 100:.2f}%",
                    "Imbal. Precision": f"{im['precision'] * 100:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            for mname, mm in metrics["models"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=mm["roc_curve"]["fpr"],
                        y=mm["roc_curve"]["tpr"],
                        mode="lines",
                        name=f"{mname} (AUC {mm['roc_auc']:.3f})",
                        line=dict(color=MODEL_COLORS.get(mname, ACCENT_BLUE), width=2.4),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Guess",
                    line=dict(color="#64748B", width=1.2, dash="dash"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curve (Balanced Test Set)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Recall)",
            )
            st.plotly_chart(style_plotly(fig_roc, height=370), width="stretch")

        with c2:
            fig_pr = go.Figure()
            for mname, mm in metrics["models"].items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=mm["pr_curve"]["recall"],
                        y=mm["pr_curve"]["precision"],
                        mode="lines",
                        name=f"{mname} (AP {mm['pr_auc']:.3f})",
                        line=dict(color=MODEL_COLORS.get(mname, ACCENT_BLUE), width=2.4),
                    )
                )
            fig_pr.update_layout(
                title="Precision–Recall Curve (Balanced Test Set)",
                xaxis_title="Recall",
                yaxis_title="Precision",
            )
            st.plotly_chart(style_plotly(fig_pr, height=370), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            cm = (
                sel_metrics["confusion_matrix"]
                if eval_mode == "Balanced Holdout Test Set"
                else sel_metrics["imbalanced_eval"]["confusion_matrix"]
            )
            cm_arr = np.array(cm)
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm_arr,
                    x=["Predicted Legit", "Predicted Fraud"],
                    y=["Actual Legit", "Actual Fraud"],
                    text=[[f"{v:,}" for v in row] for row in cm_arr],
                    texttemplate="%{text}",
                    textfont={"size": 16, "color": "#F8FAFC"},
                    colorscale=[[0, "#131C31"], [0.5, "#0E7490"], [1, ACCENT_TEAL]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix — {selected_model_name}",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(style_plotly(fig_cm, height=350), width="stretch")

        with c4:
            imp_df = pd.DataFrame(feature_importance[selected_model_name][:15]).sort_values("importance")
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale=["#0E7490", ACCENT_TEAL],
                title=f"Top 15 Features — {selected_model_name}",
            )
            fig_imp.update_layout(
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_title="Importance / |Coefficient|",
            )
            st.plotly_chart(style_plotly(fig_imp, height=350), width="stretch")

    # -------------------------------------------------------------------------
    # TAB 4: DATASET INSIGHTS
    # -------------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Data Analysis (Upgraded from Notebook)")

        e1, e2 = st.columns(2)
        with e1:
            fig_imb = go.Figure(
                go.Pie(
                    labels=["Legitimate (0)", "Fraudulent (1)"],
                    values=[dataset_info["legit_rows"], dataset_info["fraud_rows"]],
                    hole=0.62,
                    marker=dict(colors=[ACCENT_TEAL, ACCENT_ROSE]),
                    textinfo="label+percent",
                )
            )
            fig_imb.update_layout(
                title=f"Full Dataset Class Balance ({dataset_info['total_rows']:,} rows)",
                annotations=[
                    dict(
                        text=f"{dataset_info['fraud_rate_pct']:.3f}%<br>Fraud",
                        x=0.5,
                        y=0.5,
                        font_size=15,
                        showarrow=False,
                        font_color=TEXT_PRIMARY,
                    )
                ],
            )
            st.plotly_chart(style_plotly(fig_imb, height=350), width="stretch")

        with e2:
            legit_amt = dataset_info["legit_amount_stats"]
            fraud_amt = dataset_info["fraud_amount_stats"]
            amt_summary = pd.DataFrame(
                {
                    "Metric": ["Mean ($)", "Median ($)", "75th Percentile ($)", "Std Dev ($)", "Max ($)"],
                    "Legitimate": [
                        f"{legit_amt['mean']:,.2f}",
                        f"{legit_amt['median']:,.2f}",
                        f"{legit_amt['p75']:,.2f}",
                        f"{legit_amt['std']:,.2f}",
                        f"{legit_amt['max']:,.2f}",
                    ],
                    "Fraudulent": [
                        f"{fraud_amt['mean']:,.2f}",
                        f"{fraud_amt['median']:,.2f}",
                        f"{fraud_amt['p75']:,.2f}",
                        f"{fraud_amt['std']:,.2f}",
                        f"{fraud_amt['max']:,.2f}",
                    ],
                }
            )
            st.markdown("##### Transaction Amount Summary (Full Dataset)")
            st.dataframe(amt_summary, hide_index=True, width="stretch")
            st.caption(
                f"Balanced under-sampled dataset used for training: "
                f"**{dataset_info['undersampled_legit']:,}** legitimate + "
                f"**{dataset_info['undersampled_fraud']:,}** fraudulent = "
                f"**{dataset_info['undersampled_rows']:,}** transactions "
                f"({dataset_info['train_rows']:,} train / {dataset_info['test_rows']:,} test)."
            )

        eda_df = sample_df.copy()
        eda_df["Label"] = np.where(eda_df["Class"] == 1, "Fraudulent", "Legitimate")

        d1, d2 = st.columns(2)
        with d1:
            fig_amt_hist = px.histogram(
                eda_df,
                x="Amount",
                color="Label",
                nbins=45,
                barmode="overlay",
                opacity=0.72,
                log_y=True,
                color_discrete_map={"Legitimate": ACCENT_TEAL, "Fraudulent": ACCENT_ROSE},
                title="Distribution of Transaction Amount (Log Scale)",
            )
            fig_amt_hist.update_layout(xaxis_title="Transaction Amount ($)", yaxis_title="Count (log)")
            st.plotly_chart(style_plotly(fig_amt_hist, height=350), width="stretch")

        with d2:
            fig_box = px.box(
                eda_df[eda_df["Amount"] <= 1000],
                x="Label",
                y="Amount",
                color="Label",
                color_discrete_map={"Legitimate": ACCENT_TEAL, "Fraudulent": ACCENT_ROSE},
                title="Transaction Amount Box Plot (≤ $1,000)",
            )
            fig_box.update_layout(showlegend=False, xaxis_title="Class", yaxis_title="Transaction Amount ($)")
            st.plotly_chart(style_plotly(fig_box, height=350), width="stretch")

        # Mean PCA profile comparison
        pca_cols = [c for c in feature_names if c.startswith("V")]
        means_df = pd.DataFrame(
            {
                "Feature": pca_cols,
                "Legitimate Mean": [feature_stats[c]["legit_mean"] for c in pca_cols],
                "Fraudulent Mean": [feature_stats[c]["fraud_mean"] for c in pca_cols],
            }
        )
        means_long = means_df.melt(id_vars="Feature", var_name="Class", value_name="Mean Value")
        fig_prof = px.bar(
            means_long,
            x="Feature",
            y="Mean Value",
            color="Class",
            barmode="group",
            color_discrete_map={"Legitimate Mean": ACCENT_TEAL, "Fraudulent Mean": ACCENT_ROSE},
            title="Mean PCA Component Values: Legitimate vs. Fraudulent",
        )
        st.plotly_chart(style_plotly(fig_prof, height=360), width="stretch")

        with st.expander("Preview balanced sample dataset (`models/sample_transactions.csv`)"):
            st.dataframe(sample_df.head(50), width="stretch")


if __name__ == "__main__":
    main()
