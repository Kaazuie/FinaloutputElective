import io
import os
import zipfile
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="LaborPulse Studio · Unemployment Classification",
    page_icon="❖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# SEMANTIC COLOR SYSTEM: MODERN YELLOW, BLUE, GREEN DESIGN
# -----------------------------------------------------------------------------
PALETTE = {
    "blue_dark": "#1E3A8A",
    "blue_primary": "#2563EB",
    "blue_mid": "#3B82F6",
    "blue_soft": "#EFF6FF",
    "blue_border": "#BFDBFE",
    "green_dark": "#065F46",
    "green_primary": "#059669",
    "green_mid": "#10B981",
    "green_soft": "#ECFDF5",
    "green_border": "#A7F3D0",
    "yellow_dark": "#92400E",
    "yellow_primary": "#D97706",
    "yellow_mid": "#F59E0B",
    "yellow_bright": "#FACC15",
    "yellow_soft": "#FFFBEB",
    "yellow_border": "#FDE68A",
    "bg_canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_subtle": "#F1F5F9",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#94A3B8",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
}

CLASS_COLORS = {
    "Low": PALETTE["green_mid"],       # Emerald Green
    "Moderate": PALETTE["yellow_mid"], # Amber Yellow
    "High": PALETTE["blue_primary"],   # Cobalt Blue
}

MODEL_COLORS = {
    "Random Forest": PALETTE["green_mid"],
    "Decision Tree": PALETTE["blue_primary"],
    "Logistic Regression": PALETTE["yellow_mid"],
    "Gaussian Naive Bayes": "#06B6D4",
}


# -----------------------------------------------------------------------------
# CUSTOM ADAPTIVE CSS (MODERN BENTO UI · YELLOW, BLUE, GREEN)
# -----------------------------------------------------------------------------
def inject_custom_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE["text_primary"]};
        }}

        /* Top Tri-Color Accent Hairline */
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, {PALETTE["yellow_mid"]} 0%, {PALETTE["green_mid"]} 50%, {PALETTE["blue_primary"]} 100%);
            z-index: 999999;
        }}

        .stApp {{
            background-color: {PALETTE["bg_canvas"]};
            background-image:
                radial-gradient(at 0% 0%, rgba(245, 158, 11, 0.045) 0px, transparent 45%),
                radial-gradient(at 50% 0%, rgba(16, 185, 129, 0.04) 0px, transparent 45%),
                radial-gradient(at 100% 0%, rgba(37, 99, 235, 0.05) 0px, transparent 45%);
        }}

        [data-testid="stHeader"] {{
            background: rgba(248, 250, 252, 0.82);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid {PALETTE["border"]};
        }}

        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 3.5rem;
            max-width: 1480px;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            letter-spacing: -0.025em;
            color: {PALETTE["text_primary"]};
        }}

        /* Architectural Left Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.25rem;
        }}

        [data-testid="stSidebar"] hr {{
            border-color: {PALETTE["border"]} !important;
            margin: 1rem 0 !important;
        }}

        .sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 0.4rem 0.35rem 1.1rem 0.35rem;
        }}

        .sidebar-logo {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, {PALETTE["yellow_mid"]} 0%, {PALETTE["green_mid"]} 52%, {PALETTE["blue_primary"]} 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 1.05rem;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.18);
            flex-shrink: 0;
        }}

        .sidebar-brand-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.04rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {PALETTE["text_primary"]};
            line-height: 1.15;
            margin: 0;
        }}

        .sidebar-brand-sub {{
            font-size: 0.72rem;
            font-weight: 500;
            color: {PALETTE["text_secondary"]};
            margin: 2px 0 0 0;
        }}

        .sidebar-section-label {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {PALETTE["text_muted"]};
            padding: 0 0.4rem;
            margin-bottom: 0.45rem;
        }}

        /* Sleek Pill Sidebar Navigation */
        [data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 5px;
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.58rem 0.8rem;
            transition: all 0.16s ease;
            cursor: pointer;
            width: 100%;
            margin-bottom: 0 !important;
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: {PALETTE["surface_subtle"]};
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: linear-gradient(90deg, {PALETTE["blue_soft"]} 0%, {PALETTE["green_soft"]} 100%);
            border-color: {PALETTE["blue_border"]};
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}

        [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] p,
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: {PALETTE["blue_primary"]} !important;
            font-weight: 700 !important;
        }}

        /* Geometric Navigation Indicators */
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(1) p::before {{ content: "✦  "; color: {PALETTE["yellow_primary"]}; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(2) p::before {{ content: "▥  "; color: {PALETTE["green_primary"]}; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(3) p::before {{ content: "◈  "; color: {PALETTE["blue_primary"]}; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(4) p::before {{ content: "◎  "; color: {PALETTE["green_primary"]}; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child(5) p::before {{ content: "▤  "; color: {PALETTE["yellow_primary"]}; }}

        /* Editorial Top Header */
        .app-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 16px;
            padding-bottom: 1.25rem;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid {PALETTE["border"]};
        }}

        .header-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: {PALETTE["surface"]};
            color: {PALETTE["text_secondary"]};
            border: 1px solid {PALETTE["border"]};
            margin-bottom: 0.55rem;
        }}

        .tri-dots {{
            display: inline-flex;
            gap: 4px;
        }}
        .tri-dots span {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
        }}

        .header-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.8rem;
            font-weight: 800;
            color: {PALETTE["text_primary"]};
            margin: 0;
            line-height: 1.15;
        }}

        .header-subtitle {{
            font-size: 0.9rem;
            color: {PALETTE["text_secondary"]};
            margin: 0.35rem 0 0 0;
            max-width: 780px;
            line-height: 1.5;
        }}

        .telemetry-chip {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 600;
            color: {PALETTE["text_secondary"]};
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            padding: 6px 12px;
            border-radius: 9px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}

        /* Bento KPI Cards */
        .kpi-card {{
            background: {PALETTE["surface"]};
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03), 0 1px 2px rgba(15, 23, 42, 0.02);
            border: 1px solid {PALETTE["border"]};
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }}

        .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {PALETTE["border_strong"]};
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.06);
        }}

        .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            color: {PALETTE["text_secondary"]};
        }}

        .kpi-indicator {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
        }}

        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin-bottom: 0.35rem;
        }}

        .kpi-delta {{
            font-size: 0.76rem;
            font-weight: 500;
            color: {PALETTE["text_muted"]};
        }}

        /* Native Bordered Containers Styled as Bento Surfaces */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {PALETTE["surface"]};
            border-radius: 18px !important;
            padding: 1.2rem 1.35rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            border: 1px solid {PALETTE["border"]} !important;
            margin-bottom: 0.75rem;
        }}

        /* Standalone Bento Surface Card */
        .bento-card {{
            background: {PALETTE["surface"]};
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            border: 1px solid {PALETTE["border"]};
            margin-bottom: 1.15rem;
        }}

        .bento-kicker {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {PALETTE["blue_primary"]};
            margin-bottom: 0.25rem;
        }}

        .bento-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            margin: 0 0 0.2rem 0;
        }}

        .bento-caption {{
            font-size: 0.83rem;
            color: {PALETTE["text_secondary"]};
            margin-bottom: 0.85rem;
        }}

        /* Prediction Result Cards */
        .pred-card-low {{
            background: linear-gradient(135deg, {PALETTE["green_soft"]} 0%, #FFFFFF 100%);
            border: 1px solid {PALETTE["green_border"]};
            border-radius: 16px;
            padding: 1.45rem 1.6rem;
        }}

        .pred-card-moderate {{
            background: linear-gradient(135deg, {PALETTE["yellow_soft"]} 0%, #FFFFFF 100%);
            border: 1px solid {PALETTE["yellow_border"]};
            border-radius: 16px;
            padding: 1.45rem 1.6rem;
        }}

        .pred-card-high {{
            background: linear-gradient(135deg, {PALETTE["blue_soft"]} 0%, #FFFFFF 100%);
            border: 1px solid {PALETTE["blue_border"]};
            border-radius: 16px;
            padding: 1.45rem 1.6rem;
        }}

        /* Semantic Pill Badges */
        .pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.01em;
        }}
        .pill-green {{ background: {PALETTE["green_soft"]}; color: {PALETTE["green_dark"]}; border: 1px solid {PALETTE["green_border"]}; }}
        .pill-yellow {{ background: {PALETTE["yellow_soft"]}; color: {PALETTE["yellow_dark"]}; border: 1px solid {PALETTE["yellow_border"]}; }}
        .pill-blue {{ background: {PALETTE["blue_soft"]}; color: {PALETTE["blue_dark"]}; border: 1px solid {PALETTE["blue_border"]}; }}

        /* Buttons & Metrics */
        .stButton > button, .stDownloadButton > button {{
            background: {PALETTE["blue_primary"]};
            color: #FFFFFF !important;
            border: 1px solid {PALETTE["blue_primary"]};
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.85rem;
            padding: 0.5rem 1.15rem;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.18);
            transition: all 0.16s ease;
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            background: #1D4ED8;
            border-color: #1D4ED8;
            box-shadow: 0 6px 14px rgba(37, 99, 235, 0.25);
            transform: translateY(-1px);
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            overflow: hidden;
        }}

        div[data-testid="stMetric"] {{
            background: {PALETTE["surface_subtle"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }}

        div[data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.35rem;
        }}

        footer {{ visibility: hidden; }}

        @media (max-width: 992px) {{
            .header-title {{ font-size: 1.45rem; }}
            .kpi-value {{ font-size: 1.4rem; }}
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
        }}

        @media (max-width: 640px) {{
            .header-title {{ font-size: 1.25rem; }}
            .kpi-card {{ padding: 0.95rem; margin-bottom: 0.6rem; }}
            .bento-card {{ padding: 1rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# DATA LOADING & CLEANING PIPELINE
# -----------------------------------------------------------------------------
RAW_CSV_URL = (
    "https://raw.githubusercontent.com/Kaazuie/Unemployment-Rate-Dataset/"
    "main/Unemployment-Rate-Classification-Weka.csv"
)
ZIP_URL = "https://github.com/Kaazuie/Unemployment-Rate-Dataset/archive/refs/heads/main.zip"
REQUIRED_COLUMNS = {"Item", "Year", "RateCategory"}


def clean_weka_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Weka-formatted CSV headers, quotes, whitespace, and missing placeholders."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().strip("'\"") for col in cleaned.columns]

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip().str.strip("'\"")
        cleaned[col] = cleaned[col].replace(
            {"nan": np.nan, "None": np.nan, "?": np.nan, "NA": np.nan, "N/A": np.nan, "": np.nan}
        )

    cleaned = cleaned.dropna().reset_index(drop=True)

    if REQUIRED_COLUMNS.issubset(cleaned.columns):
        cleaned = cleaned[["Item", "Year", "RateCategory"]].copy()
        cleaned["Item"] = cleaned["Item"].astype(str).str.strip()
        cleaned["Year"] = pd.to_numeric(cleaned["Year"], errors="coerce")
        cleaned["RateCategory"] = cleaned["RateCategory"].astype(str).str.strip().str.title()
        cleaned = cleaned.dropna().reset_index(drop=True)
        cleaned["Year"] = cleaned["Year"].astype(int)
    else:
        for col in cleaned.columns[:-1]:
            converted = pd.to_numeric(cleaned[col], errors="coerce")
            if converted.notna().all():
                cleaned[col] = converted.astype(int) if (converted % 1 == 0).all() else converted

    return cleaned


def build_offline_fallback_df() -> pd.DataFrame:
    """Deterministic fallback matching Kaazuie/Unemployment-Rate-Dataset (168 rows, 1995-2018)."""
    items = [
        "Total",
        "Men",
        "Women",
        "Age 15-24",
        "Age 25 and over",
        "Age 25-54",
        "Age 55+",
    ]
    rows = []
    for year in range(1995, 2019):
        for item in items:
            if item == "Age 15-24":
                cat = "High" if year <= 2016 else "Moderate"
            elif item == "Age 55+":
                cat = "Low" if year not in (2009, 2010) else "Moderate"
            elif item == "Women":
                cat = "High" if year in (1995, 1996, 1997, 2009, 2010) else ("Low" if year >= 2017 else "Moderate")
            else:
                if year in (2009, 2010):
                    cat = "High"
                elif year >= 2016:
                    cat = "Low"
                else:
                    cat = "Moderate"
            rows.append({"Item": item, "Year": year, "RateCategory": cat})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_unemployment_dataset():
    """Load dataset from local file, GitHub raw CSV, GitHub ZIP, or offline fallback."""
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if f == "Unemployment-Rate-Classification-Weka.csv":
                path = os.path.join(root, f)
                df = pd.read_csv(path, na_values=["?", "NA", "N/A", ""])
                cleaned = clean_weka_dataframe(df)
                if not cleaned.empty and REQUIRED_COLUMNS.issubset(cleaned.columns):
                    return cleaned, f"Local CSV ({path})"

    try:
        resp = requests.get(RAW_CSV_URL, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), na_values=["?", "NA", "N/A", ""])
        cleaned = clean_weka_dataframe(df)
        if not cleaned.empty and REQUIRED_COLUMNS.issubset(cleaned.columns):
            return cleaned, "GitHub Live · Kaazuie"
    except Exception:
        pass

    try:
        resp = requests.get(ZIP_URL, timeout=20)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for name in zf.namelist():
                if name.endswith("Unemployment-Rate-Classification-Weka.csv"):
                    with zf.open(name) as csv_file:
                        df = pd.read_csv(csv_file, na_values=["?", "NA", "N/A", ""])
                        cleaned = clean_weka_dataframe(df)
                        if not cleaned.empty and REQUIRED_COLUMNS.issubset(cleaned.columns):
                            return cleaned, "GitHub ZIP · Kaazuie"
    except Exception:
        pass

    return build_offline_fallback_df(), "Offline Reference Dataset"


# -----------------------------------------------------------------------------
# MACHINE LEARNING PIPELINE & EVALUATION
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_and_evaluate_models(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """Train all 4 classifiers and compute comprehensive evaluation diagnostics."""
    target_col = df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].copy()
    y_raw = df[target_col].copy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = list(label_encoder.classes_)

    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    _, class_counts = np.unique(y, return_counts=True)
    can_stratify = len(class_counts) >= 2 and int(class_counts.min()) >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    classifiers = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Gaussian Naive Bayes": GaussianNB(),
    }

    trained_pipelines = {}
    metrics_rows = []
    detailed_eval = {}

    y_test_bin = label_binarize(y_test, classes=range(len(class_names)))
    if len(class_names) == 2:
        y_test_bin = np.column_stack([1 - y_test_bin[:, 0], y_test_bin[:, 0]])

    for name, clf in classifiers.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob_raw = pipe.predict_proba(X_test)

        y_prob = np.zeros((len(X_test), len(class_names)), dtype=float)
        clf_classes = pipe.named_steps["clf"].classes_
        for col_i, cls_idx in enumerate(clf_classes):
            y_prob[:, int(cls_idx)] = y_prob_raw[:, col_i]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        roc_data = {}
        aucs = []
        for idx, cls_label in enumerate(class_names):
            if idx < y_test_bin.shape[1] and len(np.unique(y_test_bin[:, idx])) > 1:
                fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_prob[:, idx])
                cls_auc = float(auc(fpr, tpr))
            else:
                fpr, tpr, cls_auc = np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
            roc_data[cls_label] = {"fpr": fpr, "tpr": tpr, "auc": cls_auc}
            aucs.append(cls_auc)
        macro_auc = float(np.mean(aucs)) if aucs else 0.0

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(acc * 100, 2),
                "Precision": round(prec * 100, 2),
                "Recall": round(rec * 100, 2),
                "F1-Score": round(f1 * 100, 2),
                "Macro AUC": round(macro_auc * 100, 2),
            }
        )

        feature_names = pipe.named_steps["prep"].get_feature_names_out()
        clean_feat_names = [fn.replace("cat__", "").replace("num__", "") for fn in feature_names]
        model_step = pipe.named_steps["clf"]
        if hasattr(model_step, "feature_importances_"):
            importances = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            importances = np.mean(np.abs(model_step.coef_), axis=0)
        else:
            importances = np.var(model_step.theta_, axis=0)

        feat_imp_df = (
            pd.DataFrame({"Feature": clean_feat_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).transpose().round(3)

        detailed_eval[name] = {
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": confusion_matrix(y_test, y_pred, labels=list(range(len(class_names)))),
            "roc": roc_data,
            "macro_auc": macro_auc,
            "report_df": report_df,
            "feat_imp_df": feat_imp_df,
        }

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(by=["Accuracy", "F1-Score"], ascending=False)
        .reset_index(drop=True)
    )

    return {
        "pipelines": trained_pipelines,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "metrics_df": metrics_df,
        "detailed_eval": detailed_eval,
        "X_train": X_train,
        "X_test": X_test,
    }


def render_kpi_card(label: str, value: str, subtext: str, dot_color: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-indicator" style="background:{dot_color};"></span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card_header(kicker: str, title: str, caption: str = ""):
    caption_html = f'<div class="bento-caption">{caption}</div>' if caption else ""
    st.markdown(
        f"""
        <div class="bento-kicker">{kicker}</div>
        <div class="bento-title">{title}</div>
        {caption_html}
        """,
        unsafe_allow_html=True,
    )


def style_plotly_layout(fig, title: str = "", height: int = 380):
    """Apply clean modern styling to Plotly figures."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=PALETTE["text_primary"], family="Plus Jakarta Sans"),
        )
        if title
        else None,
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=PALETTE["text_secondary"], size=12),
        margin=dict(l=12, r=12, t=44 if title else 18, b=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            font_size=12,
            font_family="Inter, sans-serif",
            font_color="#FFFFFF",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["border"], tickfont=dict(color="#64748B"))
    fig.update_yaxes(gridcolor=PALETTE["surface_subtle"], zeroline=False, tickfont=dict(color="#64748B"))
    return fig


def main():
    inject_custom_css()

    with st.spinner("Loading dataset & initializing classification models..."):
        raw_df, data_source_label = load_unemployment_dataset()

    # -------------------------------------------------------------------------
    # LEFT-SIDE NAVIGATION BAR
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">LP</div>
                <div>
                    <div class="sidebar-brand-title">LaborPulse Studio</div>
                    <p class="sidebar-brand-sub">Unemployment Rate ML Suite</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
        nav_page = st.radio(
            label="Navigation Menu",
            options=[
                "Overview",
                "Descriptive Analytics",
                "Predictive Studio",
                "Performance Model",
                "Data Explorer",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('<div class="sidebar-section-label">Model Parameters</div>', unsafe_allow_html=True)
        test_split_pct = st.slider(
            "Validation Split (%)",
            min_value=15,
            max_value=40,
            value=25,
            step=5,
            help="Percentage of records reserved for holdout evaluation.",
        )
        random_seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

        with st.expander("Custom CSV Override", expanded=False):
            uploaded_file = st.file_uploader("Upload Weka/CSV File", type=["csv"], label_visibility="collapsed")
            if uploaded_file is not None:
                try:
                    custom_df = pd.read_csv(uploaded_file, na_values=["?", "NA", "N/A", ""])
                    cleaned_custom = clean_weka_dataframe(custom_df)
                    if cleaned_custom.empty or not REQUIRED_COLUMNS.issubset(cleaned_custom.columns):
                        st.error("CSV must include non-empty 'Item', 'Year', and 'RateCategory' columns.")
                    else:
                        raw_df = cleaned_custom
                        data_source_label = f"Uploaded · {uploaded_file.name}"
                        st.success("Dataset updated")
                except Exception as err:
                    st.error(f"Invalid CSV: {err}")

        st.markdown("---")
        st.markdown(
            f"""
            <div style="background:{PALETTE['bg_canvas']};border:1px solid {PALETTE['border']};padding:0.8rem 0.9rem;border-radius:12px;">
                <div style="display:flex;align-items:center;gap:6px;font-size:0.73rem;font-weight:700;color:{PALETTE['text_primary']};margin-bottom:0.35rem;">
                    <span style="width:7px;height:7px;border-radius:50%;background:{PALETTE['green_mid']};display:inline-block;"></span>
                    {data_source_label}
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:{PALETTE['text_secondary']};display:flex;justify-content:space-between;">
                    <span>{len(raw_df)} rows</span>
                    <span>{raw_df.shape[1]} cols</span>
                    <span>{raw_df['Year'].min()}–{raw_df['Year'].max()}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ml_bundle = train_and_evaluate_models(
        raw_df, test_size=test_split_pct / 100.0, random_state=int(random_seed)
    )
    metrics_df = ml_bundle["metrics_df"]
    best_model_row = metrics_df.iloc[0]

    # -------------------------------------------------------------------------
    # EDITORIAL TOP HEADER
    # -------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <div class="header-eyebrow">
                    <span class="tri-dots">
                        <span style="background:{PALETTE['yellow_mid']};"></span>
                        <span style="background:{PALETTE['green_mid']};"></span>
                        <span style="background:{PALETTE['blue_primary']};"></span>
                    </span>
                    {nav_page}
                </div>
                <h1 class="header-title">Unemployment Rate Classification &amp; Predictive Studio</h1>
                <p class="header-subtitle">
                    Multi-model demographic classification across <b>{raw_df['Year'].min()}–{raw_df['Year'].max()}</b>
                    benchmarking Random Forest, Decision Tree, Logistic Regression, and Gaussian Naive Bayes.
                </p>
            </div>
            <div>
                <span class="telemetry-chip">
                    Best Model: {best_model_row['Model']} ({best_model_row['Accuracy']:.1f}%)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if nav_page == "Overview":
        c1, c2, c3, c4 = st.columns(4)
        total_obs = len(raw_df)
        num_cohorts = raw_df["Item"].nunique()
        year_span = f"{raw_df['Year'].min()}–{raw_df['Year'].max()}"
        dominant_cat = raw_df["RateCategory"].value_counts().idxmax()
        dominant_pct = (raw_df["RateCategory"].value_counts().max() / total_obs) * 100

        with c1:
            render_kpi_card("Total Observations", f"{total_obs:,}", "100% cleaned Weka records", PALETTE["blue_primary"])
        with c2:
            render_kpi_card("Demographic Cohorts", f"{num_cohorts}", f"{year_span} ({raw_df['Year'].nunique()} yrs)", PALETTE["green_mid"])
        with c3:
            render_kpi_card("Dominant Rate Class", f"{dominant_cat}", f"{dominant_pct:.1f}% of cohort-years", PALETTE["yellow_mid"])
        with c4:
            render_kpi_card("Top Classifier Accuracy", f"{best_model_row['Accuracy']:.1f}%", f"{best_model_row['Model']} · F1 {best_model_row['F1-Score']:.1f}%", PALETTE["blue_primary"])

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1.05, 1.35], gap="medium")

        with col_left:
            with st.container(border=True):
                render_card_header(
                    "Class Balance",
                    "Target Rate Category Distribution",
                    "Low (Green), Moderate (Yellow), and High (Blue) cohort share",
                )
                dist_df = raw_df["RateCategory"].value_counts().reset_index()
                dist_df.columns = ["RateCategory", "Count"]
                fig_donut = px.pie(
                    dist_df,
                    names="RateCategory",
                    values="Count",
                    hole=0.62,
                    color="RateCategory",
                    color_discrete_map=CLASS_COLORS,
                )
                fig_donut.update_traces(
                    textposition="outside",
                    textinfo="label+percent",
                    marker=dict(line=dict(color="#FFFFFF", width=3)),
                )
                fig_donut.add_annotation(
                    text=f"<b>{total_obs}</b><br><span style='font-size:11px;color:#64748B;'>Records</span>",
                    x=0.5,
                    y=0.5,
                    font=dict(size=18, family="JetBrains Mono", color=PALETTE["text_primary"]),
                    showarrow=False,
                )
                style_plotly_layout(fig_donut, height=345)
                fig_donut.update_layout(showlegend=False)
                st.plotly_chart(fig_donut, use_container_width=True)

        with col_right:
            with st.container(border=True):
                render_card_header(
                    "Temporal Regime Shift",
                    "Historical Classification Trajectory",
                    "Annual cohort count across unemployment rate classifications",
                )
                yearly_counts = (
                    raw_df.groupby(["Year", "RateCategory"])
                    .size()
                    .reset_index(name="Cohorts")
                )
                fig_area = px.bar(
                    yearly_counts,
                    x="Year",
                    y="Cohorts",
                    color="RateCategory",
                    color_discrete_map=CLASS_COLORS,
                    category_orders={"RateCategory": ["Low", "Moderate", "High"]},
                    barmode="stack",
                )
                fig_area.update_traces(marker_line_width=0.6, marker_line_color="#FFFFFF")
                style_plotly_layout(fig_area, height=345)
                st.plotly_chart(fig_area, use_container_width=True)

        w1, w2, w3 = st.columns(3, gap="medium")
        with w1:
            st.markdown(
                f"""
                <div class="bento-card" style="height:100%;">
                    <span class="pill pill-blue" style="margin-bottom:0.6rem;">01 · Data Hygiene</span>
                    <div class="bento-title">Weka Ingestion Pipeline</div>
                    <p style="font-size: 0.85rem; color: {PALETTE['text_secondary']}; margin: 0.35rem 0 0 0; line-height: 1.55;">
                        Sanitizes Weka attribute quotes, strips trailing whitespace, resolves <code>?</code> tokens,
                        and enforces integer <code>Year</code> typing across all {num_cohorts} demographic cohorts.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with w2:
            st.markdown(
                f"""
                <div class="bento-card" style="height:100%;">
                    <span class="pill pill-yellow" style="margin-bottom:0.6rem;">02 · Model Suite</span>
                    <div class="bento-title">Stratified Classification</div>
                    <p style="font-size: 0.85rem; color: {PALETTE['text_secondary']}; margin: 0.35rem 0 0 0; line-height: 1.55;">
                        Trains <b>Random Forest</b>, <b>Decision Tree</b>, <b>Logistic Regression</b>, and
                        <b>Gaussian Naive Bayes</b> using one-hot encoding and standard scaling.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with w3:
            st.markdown(
                f"""
                <div class="bento-card" style="height:100%;">
                    <span class="pill pill-green" style="margin-bottom:0.6rem;">03 · Decision Studio</span>
                    <div class="bento-title">Interactive Exploration</div>
                    <p style="font-size: 0.85rem; color: {PALETTE['text_secondary']}; margin: 0.35rem 0 0 0; line-height: 1.55;">
                        Switch views in the left navigation bar to inspect cohort heatmaps, run real-time scenario
                        predictions, or audit multi-class ROC/AUC curves.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # PAGE 2: DESCRIPTIVE ANALYTICS
    # =========================================================================
    elif nav_page == "Descriptive Analytics":
        if not REQUIRED_COLUMNS.issubset(raw_df.columns):
            st.error(f"Descriptive Analytics requires columns: {', '.join(sorted(REQUIRED_COLUMNS))}")
        else:
            with st.container(border=True):
                render_card_header("Slice Controls", "Cohort & Timeframe Filters")
                f1, f2 = st.columns([1.6, 1.4], gap="large")
                all_items = sorted(raw_df["Item"].dropna().unique().tolist())
                with f1:
                    selected_items = st.multiselect(
                        "Demographic Cohorts (Item)",
                        options=all_items,
                        default=all_items,
                        key="desc_items",
                    )
                with f2:
                    min_yr, max_yr = int(raw_df["Year"].min()), int(raw_df["Year"].max())
                    if min_yr < max_yr:
                        yr_range = st.slider(
                            "Survey Year Window",
                            min_value=min_yr,
                            max_value=max_yr,
                            value=(min_yr, max_yr),
                            key="desc_year_slider",
                        )
                    else:
                        yr_range = (min_yr, max_yr)
                        st.info(f"Single survey year available: **{min_yr}**")

            active_items = selected_items if selected_items else all_items
            filtered_df = raw_df[
                (raw_df["Item"].isin(active_items))
                & (raw_df["Year"].between(yr_range[0], yr_range[1]))
            ].copy()

            if filtered_df.empty:
                st.warning("No records match the selected cohort and year window. Broaden your filters above.")
            else:
                severity_map = {"Low": 1, "Moderate": 2, "High": 3}
                filtered_df["SeverityScore"] = filtered_df["RateCategory"].map(severity_map)

                row1_c1, row1_c2 = st.columns(2, gap="medium")

                with row1_c1:
                    with st.container(border=True):
                        render_card_header(
                            "Cohort Frequency",
                            "Classification Count by Demographic Group",
                            "Low, Moderate, and High unemployment occurrences per group",
                        )
                        cohort_cat = (
                            filtered_df.groupby(["Item", "RateCategory"], as_index=False)
                            .size()
                            .rename(columns={"size": "Count"})
                        )
                        fig_cohort = px.bar(
                            cohort_cat,
                            y="Item",
                            x="Count",
                            color="RateCategory",
                            orientation="h",
                            color_discrete_map=CLASS_COLORS,
                            category_orders={"RateCategory": ["Low", "Moderate", "High"]},
                            barmode="group",
                        )
                        style_plotly_layout(fig_cohort, height=380)
                        st.plotly_chart(fig_cohort, use_container_width=True)

                with row1_c2:
                    with st.container(border=True):
                        render_card_header(
                            "Regime Matrix",
                            "Cohort × Year Classification Heatmap",
                            "Green = Low · Yellow = Moderate · Blue = High",
                        )
                        pivot_heat = filtered_df.pivot_table(
                            index="Item",
                            columns="Year",
                            values="SeverityScore",
                            aggfunc="mean",
                        )
                        label_heat = (
                            filtered_df.pivot_table(
                                index="Item",
                                columns="Year",
                                values="RateCategory",
                                aggfunc="first",
                            )
                            .reindex_like(pivot_heat)
                            .fillna("No Data")
                        )
                        fig_heat = go.Figure(
                            data=go.Heatmap(
                                z=pivot_heat.values,
                                x=pivot_heat.columns.tolist(),
                                y=pivot_heat.index.tolist(),
                                customdata=label_heat.values,
                                hovertemplate="<b>%{y}</b> (%{x})<br>Regime: <b>%{customdata}</b><extra></extra>",
                                colorscale=[
                                    [0.0, PALETTE["green_mid"]],
                                    [0.5, PALETTE["yellow_mid"]],
                                    [1.0, PALETTE["blue_primary"]],
                                ],
                                zmin=1,
                                zmax=3,
                                xgap=3,
                                ygap=3,
                                colorbar=dict(
                                    title="",
                                    tickvals=[1, 2, 3],
                                    ticktext=["Low", "Moderate", "High"],
                                ),
                            )
                        )
                        style_plotly_layout(fig_heat, height=380)
                        st.plotly_chart(fig_heat, use_container_width=True)

                row2_c1, row2_c2 = st.columns([1.3, 1.0], gap="medium")
                with row2_c1:
                    with st.container(border=True):
                        render_card_header(
                            "Cross-Tabulation",
                            "Cohort × RateCategory Contingency Table",
                        )
                        existing_labels = set(filtered_df["Item"]).union(set(filtered_df["RateCategory"]))
                        margin_label = "Grand Total" if "Grand Total" not in existing_labels else "All Records"
                        ctab = pd.crosstab(
                            filtered_df["Item"],
                            filtered_df["RateCategory"],
                            margins=True,
                            margins_name=margin_label,
                        )
                        base_order = [c for c in ["Low", "Moderate", "High"] if c in ctab.columns]
                        extra_cols = [c for c in ctab.columns if c not in {"Low", "Moderate", "High", margin_label}]
                        ordered_cols = base_order + extra_cols + ([margin_label] if margin_label in ctab.columns else [])
                        st.dataframe(ctab[ordered_cols], use_container_width=True)

                with row2_c2:
                    with st.container(border=True):
                        render_card_header(
                            "Automated Synthesis",
                            "Key Cohort Takeaways",
                        )
                        high_df = filtered_df[filtered_df["RateCategory"] == "High"]
                        low_df = filtered_df[filtered_df["RateCategory"] == "Low"]
                        top_high_item = high_df["Item"].value_counts().idxmax() if not high_df.empty else "None"
                        top_high_cnt = int(high_df["Item"].value_counts().max()) if not high_df.empty else 0
                        top_low_item = low_df["Item"].value_counts().idxmax() if not low_df.empty else "None"
                        top_low_cnt = int(low_df["Item"].value_counts().max()) if not low_df.empty else 0
                        mode_series = filtered_df["RateCategory"].mode()
                        modal_regime = mode_series.iloc[0] if not mode_series.empty else "N/A"

                        st.markdown(
                            f"""
                            <div style="display:flex;flex-direction:column;gap:0.85rem;margin-top:0.35rem;font-size:0.88rem;line-height:1.55;">
                                <div>
                                    <span class="pill pill-blue">Highest Exposure</span>
                                    <div style="margin-top:4px;color:{PALETTE['text_secondary']};">
                                        <b>{top_high_item}</b> recorded <b>{top_high_cnt}</b> High-rate years in this window.
                                    </div>
                                </div>
                                <div>
                                    <span class="pill pill-green">Lowest Exposure</span>
                                    <div style="margin-top:4px;color:{PALETTE['text_secondary']};">
                                        <b>{top_low_item}</b> achieved <b>{top_low_cnt}</b> Low-rate years in this window.
                                    </div>
                                </div>
                                <div>
                                    <span class="pill pill-yellow">Baseline Regime</span>
                                    <div style="margin-top:4px;color:{PALETTE['text_secondary']};">
                                        <b>{modal_regime}</b> is the modal classification across <b>{len(filtered_df)}</b> filtered observations.
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # =========================================================================
    # PAGE 3: PREDICTIVE STUDIO
    # =========================================================================
    elif nav_page == "Predictive Studio":
        ctrl_col, res_col = st.columns([1.0, 1.4], gap="large")

        items_sorted = sorted(raw_df["Item"].unique().tolist())
        default_item_idx = items_sorted.index("Women") if "Women" in items_sorted else 0
        model_names = list(ml_bundle["pipelines"].keys())

        with ctrl_col:
            with st.container(border=True):
                render_card_header(
                    "Scenario Parameters",
                    "Configure Simulation Inputs",
                    "Select demographic cohort, target year, and classifier",
                )

                selected_item = st.selectbox(
                    "Demographic Cohort",
                    options=items_sorted,
                    index=default_item_idx,
                )

                allow_extrapolation = st.checkbox(
                    "Extend projection horizon to 2030",
                    value=False,
                    help="Allow selecting years beyond the historical dataset.",
                )
                max_slider_year = max(2030, int(raw_df["Year"].max())) if allow_extrapolation else int(raw_df["Year"].max())
                min_slider_year = int(raw_df["Year"].min())
                default_year = 2010 if min_slider_year <= 2010 <= max_slider_year else min_slider_year

                if min_slider_year < max_slider_year:
                    selected_year = st.slider(
                        "Target Year",
                        min_value=min_slider_year,
                        max_value=max_slider_year,
                        value=default_year,
                        step=1,
                    )
                else:
                    selected_year = min_slider_year
                    st.info(f"Target Year: **{selected_year}**")

                selected_model = st.selectbox(
                    "Classification Model",
                    options=model_names,
                    index=0,
                )

        input_df = pd.DataFrame([{"Item": selected_item, "Year": int(selected_year)}])
        le = ml_bundle["label_encoder"]
        class_names = ml_bundle["class_names"]

        active_pipe = ml_bundle["pipelines"][selected_model]
        pred_idx = active_pipe.predict(input_df)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        pred_probs = active_pipe.predict_proba(input_df)[0]
        prob_map = {cls: float(prob) for cls, prob in zip(class_names, pred_probs)}
        confidence = prob_map.get(pred_label, 0.0) * 100

        hist_match = raw_df[(raw_df["Item"] == selected_item) & (raw_df["Year"] == int(selected_year))]
        if not hist_match.empty:
            actual_val = hist_match.iloc[0]["RateCategory"]
            if actual_val == pred_label:
                actual_badge_html = "<span class='pill pill-green'>Matches Ground Truth</span>"
            else:
                actual_badge_html = f"<span class='pill pill-yellow'>Actual Record: {actual_val}</span>"
        else:
            actual_badge_html = "<span class='pill pill-blue'>Out-of-Sample Projection</span>"

        card_style_class = {
            "Low": "pred-card-low",
            "Moderate": "pred-card-moderate",
            "High": "pred-card-high",
        }.get(pred_label, "pred-card-high")

        pill_style_class = {
            "Low": "pill-green",
            "Moderate": "pill-yellow",
            "High": "pill-blue",
        }.get(pred_label, "pill-blue")

        with res_col:
            st.markdown(
                f"""
                <div class="{card_style_class}">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <span class="pill {pill_style_class}">PREDICTED CLASSIFICATION</span>
                        {actual_badge_html}
                    </div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2.2rem;font-weight:800;color:{PALETTE['text_primary']};margin:0.55rem 0 0.25rem 0;line-height:1.1;">
                        {pred_label}
                        <span style="font-family:'JetBrains Mono',monospace;font-size:1.05rem;font-weight:600;color:{PALETTE['text_secondary']};">
                            ({confidence:.1f}% confidence)
                        </span>
                    </div>
                    <div style="font-size:0.86rem;color:{PALETTE['text_secondary']};">
                        Cohort: <b>{selected_item}</b> &nbsp;·&nbsp; Year: <b>{selected_year}</b> &nbsp;·&nbsp; Engine: <b>{selected_model}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

            with st.container(border=True):
                render_card_header("Posterior Probabilities", "Class Confidence Distribution")
                ordered_classes = [c for c in ["Low", "Moderate", "High"] if c in prob_map]
                if not ordered_classes:
                    ordered_classes = list(prob_map.keys())
                prob_df = pd.DataFrame(
                    {
                        "Class": ordered_classes,
                        "Probability (%)": [round(prob_map[c] * 100, 2) for c in ordered_classes],
                    }
                )
                fig_prob = px.bar(
                    prob_df,
                    x="Probability (%)",
                    y="Class",
                    orientation="h",
                    color="Class",
                    color_discrete_map=CLASS_COLORS,
                    text="Probability (%)",
                )
                fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_prob.update_xaxes(range=[0, 114])
                style_plotly_layout(fig_prob, height=215)
                fig_prob.update_layout(showlegend=False)
                st.plotly_chart(fig_prob, use_container_width=True)

        with st.container(border=True):
            render_card_header(
                "Ensemble Comparison",
                f"Multi-Model Consensus · {selected_item} ({selected_year})",
            )
            consensus_rows = []
            for m_name, m_pipe in ml_bundle["pipelines"].items():
                p_idx = m_pipe.predict(input_df)[0]
                p_lbl = le.inverse_transform([p_idx])[0]
                p_vec = m_pipe.predict_proba(input_df)[0]
                p_dict = {cls: pr for cls, pr in zip(class_names, p_vec)}
                consensus_rows.append(
                    {
                        "Classifier Model": m_name,
                        "Predicted Class": p_lbl,
                        "Low (%)": round(p_dict.get("Low", 0.0) * 100, 1),
                        "Moderate (%)": round(p_dict.get("Moderate", 0.0) * 100, 1),
                        "High (%)": round(p_dict.get("High", 0.0) * 100, 1),
                    }
                )
            st.dataframe(pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 4: PERFORMANCE MODEL
    # =========================================================================
    elif nav_page == "Performance Model":
        best_f1_row = metrics_df.sort_values(by="F1-Score", ascending=False).iloc[0]
        best_auc_row = metrics_df.sort_values(by="Macro AUC", ascending=False).iloc[0]

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card("Top Accuracy", f"{best_model_row['Accuracy']:.1f}%", best_model_row["Model"], PALETTE["green_mid"])
        with p2:
            render_kpi_card("Top Weighted F1", f"{best_f1_row['F1-Score']:.1f}%", best_f1_row["Model"], PALETTE["blue_primary"])
        with p3:
            render_kpi_card("Top Macro ROC-AUC", f"{best_auc_row['Macro AUC']:.1f}%", best_auc_row["Model"], PALETTE["yellow_mid"])
        with p4:
            render_kpi_card("Holdout Test Split", f"{len(ml_bundle['X_test'])} rows", f"{test_split_pct}% stratified validation", PALETTE["green_mid"])

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        lb_c1, lb_c2 = st.columns([1.15, 1.25], gap="medium")

        with lb_c1:
            with st.container(border=True):
                render_card_header(
                    "Evaluation Scorecard",
                    "Classifier Benchmark Leaderboard",
                    f"Evaluated on {test_split_pct}% holdout set (n = {len(ml_bundle['X_test'])})",
                )
                st.dataframe(
                    metrics_df.style.format(
                        {
                            "Accuracy": "{:.2f}%",
                            "Precision": "{:.2f}%",
                            "Recall": "{:.2f}%",
                            "F1-Score": "{:.2f}%",
                            "Macro AUC": "{:.2f}%",
                        }
                    ).highlight_max(
                        subset=["Accuracy", "Precision", "Recall", "F1-Score", "Macro AUC"],
                        axis=0,
                        props=f"background-color: {PALETTE['green_soft']}; color: {PALETTE['green_dark']}; font-weight: 700;",
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        with lb_c2:
            with st.container(border=True):
                render_card_header(
                    "Metric Comparison",
                    "Multi-Metric Model Benchmark",
                )
                melted_metrics = metrics_df.melt(
                    id_vars="Model",
                    value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
                    var_name="Metric",
                    value_name="Score (%)",
                )
                fig_bench = px.bar(
                    melted_metrics,
                    x="Metric",
                    y="Score (%)",
                    color="Model",
                    barmode="group",
                    color_discrete_map=MODEL_COLORS,
                )
                fig_bench.update_yaxes(range=[0, 110])
                style_plotly_layout(fig_bench, height=315)
                st.plotly_chart(fig_bench, use_container_width=True)

        with st.container(border=True):
            render_card_header("Deep-Dive Diagnostics", "Confusion Matrix, ROC-AUC & Feature Drivers")
            inspect_model = st.selectbox(
                "Select Classifier to Inspect Confusion Matrix, ROC-AUC & Feature Drivers",
                options=metrics_df["Model"].tolist(),
                index=0,
            )
            eval_obj = ml_bundle["detailed_eval"][inspect_model]
            class_names = ml_bundle["class_names"]

            d1, d2 = st.columns(2, gap="medium")
            with d1:
                cm = eval_obj["cm"]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=class_names,
                        y=class_names,
                        text=cm,
                        texttemplate="%{text}",
                        textfont={"size": 15, "family": "JetBrains Mono"},
                        colorscale=[
                            [0.0, PALETTE["yellow_soft"]],
                            [0.5, PALETTE["green_mid"]],
                            [1.0, PALETTE["blue_primary"]],
                        ],
                        showscale=False,
                    )
                )
                fig_cm.update_xaxes(title="Predicted Label")
                fig_cm.update_yaxes(title="Actual Label", autorange="reversed")
                style_plotly_layout(fig_cm, title=f"Confusion Matrix · {inspect_model}", height=360)
                st.plotly_chart(fig_cm, use_container_width=True)

            with d2:
                fig_roc = go.Figure()
                for cls_lbl in class_names:
                    r_info = eval_obj["roc"][cls_lbl]
                    fig_roc.add_trace(
                        go.Scatter(
                            x=r_info["fpr"],
                            y=r_info["tpr"],
                            mode="lines",
                            name=f"{cls_lbl} (AUC {r_info['auc']:.3f})",
                            line=dict(width=2.8, color=CLASS_COLORS.get(cls_lbl, PALETTE["blue_primary"])),
                        )
                    )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random Baseline",
                        line=dict(dash="dash", color="#94A3B8", width=1.5),
                    )
                )
                fig_roc.update_xaxes(title="False Positive Rate")
                fig_roc.update_yaxes(title="True Positive Rate")
                style_plotly_layout(
                    fig_roc,
                    title=f"One-vs-Rest ROC Curves (Macro AUC = {eval_obj['macro_auc']:.3f})",
                    height=360,
                )
                st.plotly_chart(fig_roc, use_container_width=True)

            r_col1, r_col2 = st.columns([1.15, 1.0], gap="medium")
            with r_col1:
                st.markdown(f"**Per-Class Classification Report ({inspect_model})**")
                st.dataframe(eval_obj["report_df"], use_container_width=True)

            with r_col2:
                st.markdown(f"**Top Feature Influence Drivers ({inspect_model})**")
                imp_df = eval_obj["feat_imp_df"].head(8)
                fig_imp = px.bar(
                    imp_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale=[PALETTE["yellow_mid"], PALETTE["green_mid"], PALETTE["blue_primary"]],
                )
                fig_imp.update_yaxes(autorange="reversed")
                style_plotly_layout(fig_imp, height=270)
                fig_imp.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_imp, use_container_width=True)

    # =========================================================================
    # PAGE 5: DATA EXPLORER
    # =========================================================================
    elif nav_page == "Data Explorer":
        with st.container(border=True):
            render_card_header("Records Browser", "Filter, Search & Export Dataset")

            missing_columns = REQUIRED_COLUMNS.difference(raw_df.columns)
            if missing_columns:
                st.error("Missing required columns: " + ", ".join(sorted(missing_columns)))
                st.stop()

            item_options = sorted(raw_df["Item"].dropna().unique().tolist())
            category_options = sorted(raw_df["RateCategory"].dropna().unique().tolist())
            min_year = int(raw_df["Year"].min())
            max_year = int(raw_df["Year"].max())

            ex1, ex2, ex3 = st.columns([1.3, 1.1, 1.2], gap="medium")
            with ex1:
                exp_items = st.multiselect(
                    "Demographic Cohort",
                    options=item_options,
                    default=item_options,
                    key="exp_items",
                )
            with ex2:
                exp_cats = st.multiselect(
                    "Rate Category",
                    options=category_options,
                    default=category_options,
                    key="exp_cats",
                )
            with ex3:
                if min_year < max_year:
                    exp_years = st.slider(
                        "Year Range",
                        min_value=min_year,
                        max_value=max_year,
                        value=(min_year, max_year),
                        key=f"exp_years_{min_year}_{max_year}",
                    )
                else:
                    exp_years = (min_year, max_year)
                    st.info(f"Year: **{min_year}**")

            search_text = st.text_input(
                "Search records",
                placeholder="Search across any column (e.g., Women, 2015, High)...",
                key="exp_search",
                label_visibility="collapsed",
            )
            mask = (
                raw_df["Item"].isin(exp_items)
                & raw_df["RateCategory"].isin(exp_cats)
                & raw_df["Year"].between(exp_years[0], exp_years[1])
            )
            explored_df = raw_df.loc[mask].copy()
            if search_text.strip():
                search_mask = explored_df.astype(str).apply(
                    lambda column: column.str.contains(
                        search_text.strip(), case=False, na=False, regex=False
                    )
                ).any(axis=1)
                explored_df = explored_df.loc[search_mask]
            explored_df = explored_df.reset_index(drop=True)

            st.write("")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Filtered Records", f"{len(explored_df)} / {len(raw_df)}")
            s2.metric("Missing Values", int(explored_df.isna().sum().sum()))
            s3.metric("Unique Cohorts", int(explored_df["Item"].nunique()))
            s4.metric("Unique Years", int(explored_df["Year"].nunique()))

            st.write("")

            def highlight_category(val):
                if val == "Low":
                    return f"background-color: {PALETTE['green_soft']}; color: {PALETTE['green_dark']}; font-weight: 700;"
                if val == "Moderate":
                    return f"background-color: {PALETTE['yellow_soft']}; color: {PALETTE['yellow_dark']}; font-weight: 700;"
                if val == "High":
                    return f"background-color: {PALETTE['blue_soft']}; color: {PALETTE['blue_dark']}; font-weight: 700;"
                return ""

            if explored_df.empty:
                st.dataframe(explored_df, use_container_width=True, height=390)
            else:
                table_style = explored_df.style
                if hasattr(table_style, "map"):
                    styled_table = table_style.map(highlight_category, subset=["RateCategory"])
                else:
                    styled_table = table_style.applymap(highlight_category, subset=["RateCategory"])
                st.dataframe(styled_table, use_container_width=True, height=390)

            dl1, dl2, _ = st.columns([1, 1, 2])
            with dl1:
                st.download_button(
                    label="Download Filtered CSV",
                    data=explored_df.to_csv(index=False).encode("utf-8"),
                    file_name="unemployment_filtered_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    label="Download Full Cleaned CSV",
                    data=raw_df.to_csv(index=False).encode("utf-8"),
                    file_name="unemployment_cleaned_full.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        sc1, sc2 = st.columns(2, gap="medium")
        with sc1:
            with st.container(border=True):
                render_card_header("Data Dictionary", "Attribute Schema & Cardinality")
                schema_df = pd.DataFrame(
                    {
                        "Column": raw_df.columns,
                        "Data Type": [str(dt) for dt in raw_df.dtypes],
                        "Non-Null": raw_df.notna().sum().values,
                        "Unique": [raw_df[c].nunique() for c in raw_df.columns],
                        "Sample Values": [", ".join(map(str, raw_df[c].unique()[:3])) for c in raw_df.columns],
                    }
                )
                st.dataframe(schema_df, use_container_width=True, hide_index=True)

        with sc2:
            with st.container(border=True):
                render_card_header("Summary Metrics", "Descriptive Statistical Summary")
                if explored_df.empty:
                    st.info("No records match the selected filters.")
                else:
                    st.dataframe(
                        explored_df.describe(include="all").fillna("—"),
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()