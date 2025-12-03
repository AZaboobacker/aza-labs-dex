import streamlit as st
import pandas as pd
import numpy as np
from textwrap import dedent
from io import StringIO
from openai import OpenAI

# ----------------#
# Config & Assets #
# ----------------#

LOGO_PATH = "aza_labs.png"

st.set_page_config(
    page_title="AzaLabs - DEX – Aza Data Explorer",
    page_icon="📊",
    layout="wide",
)

# Aza-Labs brand colors
AZA_BG = "#001529"
AZA_ORANGE = "#F58B02"
AZA_CYAN = "#00C4E8"
AZA_TEXT = "#F9FAFB"
AZA_MUTED = "#9CA3AF"

# --------------#
# Custom Styles #
# --------------#
CUSTOM_CSS = f"""
<style>
    .main {{
        background-color: {AZA_BG};
    }}
    .app-title {{
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        background: linear-gradient(120deg, {AZA_ORANGE}, {AZA_CYAN}, {AZA_TEXT});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .app-subtitle {{
        font-size: 0.95rem;
        color: {AZA_MUTED};
        margin-bottom: 1.5rem;
    }}
    .section-card {{
        border-radius: 1rem;
        padding: 1rem 1.25rem;
        margin-bottom: 1.2rem;
        background: radial-gradient(circle at top left, #0b1524, #000814);
        border: 1px solid rgba(148, 163, 184, 0.35);
        box-shadow: 0 14px 35px rgba(0, 0, 0, 0.65);
    }}
    .section-title {{
        font-size: 1.1rem;
        font-weight: 600;
        color: {AZA_TEXT};
        margin-bottom: 0.4rem;
    }}
    .section-subtitle {{
        font-size: 0.85rem;
        color: {AZA_MUTED};
        margin-bottom: 0.75rem;
    }}
    .pill {{
        display: inline-flex;
        align-items: center;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        background-color: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(55, 65, 81, 0.9);
        font-size: 0.75rem;
        color: {AZA_MUTED};
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
    }}
    .pill-dot-green {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: #22c55e;
        margin-right: 0.25rem;
    }}
    .pill-dot-orange {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: {AZA_ORANGE};
        margin-right: 0.25rem;
    }}
    .pill-dot-cyan {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: {AZA_CYAN};
        margin-right: 0.25rem;
    }}
    .aza-footer {{
        margin-top: 2rem;
        padding: 1rem 0 0.5rem 0;
        border-top: 1px solid rgba(148, 163, 184, 0.3);
    }}
    .aza-footer-text {{
        font-size: 0.85rem;
        color: {AZA_MUTED};
    }}
    .aza-footer-highlight {{
        color: {AZA_CYAN};
        font-weight: 600;
    }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --------------#
# Helper funcs  #
# --------------#


def load_dataframe(uploaded_file):
    if uploaded_file is None:
        return None, "No file uploaded."
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        return df, None
    except Exception as e:
        return None, f"Error reading file: {e}"


def summarize_dataframe(df: pd.DataFrame) -> str:
    """Create a compact text summary of the dataset for the LLM."""
    buf = StringIO()
    buf.write(f"Rows: {len(df)}, Columns: {len(df.columns)}\n\n")

    buf.write("Column overview:\n")
    for col in df.columns:
        dtype = df[col].dtype
        missing = df[col].isna().sum()
        buf.write(f"- {col} (dtype={dtype}, missing={missing})\n")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        buf.write("\nNumeric columns quick stats (mean, std, min, max):\n")
        stats = df[numeric_cols].describe().loc[["mean", "std", "min", "max"]]
        buf.write(stats.to_string())
    else:
        buf.write("\nNo numeric columns detected.\n")

    # Add a tiny sample (first 5 rows) to give flavor, but limit width
    buf.write("\n\nSample rows (first 5):\n")
    sample = df.head().copy()
    # Truncate long strings to keep prompt reasonable
    for col in sample.columns:
        if sample[col].dtype == "object":
            sample[col] = sample[col].astype(str).str.slice(0, 120)
    buf.write(sample.to_string(index=False))

    return buf.getvalue()


def detect_anomalies(df: pd.DataFrame, z_thresh: float = 3.0):
    """Very simple anomaly detection using z-scores on numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0 or len(df) == 0:
        return None

    zscores = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std(ddof=0)
    mask = (zscores.abs() > z_thresh).any(axis=1)
    anomalies = df[mask].copy()
    return anomalies


def suggest_features_and_models(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    suggestions = []

    if numeric_cols and cat_cols:
        suggestions.append(
            "• Consider supervised learning (regression or classification) using "
            f"numeric features {numeric_cols} and categorical features {cat_cols}."
        )
    elif numeric_cols:
        suggestions.append(
            "• Dataset is mostly numeric. Consider clustering (K-Means) or anomaly detection on numeric features."
        )
    elif cat_cols:
        suggestions.append(
            "• Dataset is mostly categorical. Consider frequency analysis, association rules, or text embeddings."
        )

    if len(df) >= 1000:
        suggestions.append("• With this many rows, train/validation/test splits are meaningful.")
    else:
        suggestions.append("• Limited rows; focus on exploration and simple models or data augmentation.")

    if not suggestions:
        suggestions.append("• Unable to infer strong modeling hints; explore manually.")
    return "\n".join(suggestions)


def run_ai_narrative(df: pd.DataFrame, api_key: str, model_name: str) -> str:
    """Call OpenAI using the new client interface; return narrative or error string."""
    if not api_key:
        return "AI analysis unavailable – please provide an OpenAI API key above."

    try:
        client = OpenAI(api_key=api_key)
        summary_text = summarize_dataframe(df)

        prompt = dedent(
            f"""
            You are a senior data scientist helping an engineering leader explore a dataset.

            Here is a compact description of the dataset, including schema, basic stats, and sample rows:

            {summary_text}

            Please respond with:

            1. A short natural-language overview of what this dataset seems to represent.
            2. 3–5 key patterns or insights you notice from the stats and sample.
            3. Potential data quality issues or anomalies to investigate.
            4. Concrete next steps for analysis or modeling (1-2 paragraphs).

            Keep the tone clear, concise, and professional.
            """
        ).strip()

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a concise, practical senior data scientist."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"AI analysis unavailable (error: {e}). You can still use the auto-generated statistics and charts above."


def build_markdown_report(df, overview_md, column_md, stats_md, anomalies_md, feature_md, narrative_md):
    md_parts = [
        "# AzaDEX – Aza Data Explorer Report",
        "",
        "Generated by **Aza-Labs**.",
        "",
        "## 1. Dataset Overview",
        overview_md,
        "",
        "## 2. Column Summary",
        column_md,
        "",
        "## 3. Descriptive Statistics",
        stats_md,
        "",
        "## 4. Simple Anomaly Detection",
        anomalies_md,
        "",
        "## 5. Suggested Features / Models",
        feature_md,
        "",
        "## 6. AI Narrative Interpretation",
        narrative_md,
    ]
    return "\n".join(md_parts)


# --------------#
# Layout – Hero #
# --------------#

st.markdown('<div class="app-title">AzaLabs - DEX – Aza Data Explorer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">'
    "Upload a CSV/Excel dataset and instantly get high-level summaries, simple anomaly detection, charts, "
    "modeling hints, and an AI narrative – all in one Aza-Labs–styled view."
    "</div>",
    unsafe_allow_html=True,
)

# --------------#
# Sidebar       #
# --------------#
with st.sidebar:
    st.markdown("### 🔑 OpenAI Configuration")
    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Used only within this session for AI narrative interpretation.",
    )
    model_name = st.selectbox(
        "Model",
        options=["gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 📁 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"],
    )
    st.markdown(
        """
        - Use reasonably sized files (a few MB)
        - First row should contain headers
        """
    )

    st.markdown("---")
    st.caption("Tip: You can download a full Markdown report from the main view once analysis is generated.")

# --------------#
# Main content  #
# --------------#
df, error_msg = load_dataframe(uploaded_file)

if error_msg:
    st.info("Upload a CSV or Excel file from the sidebar to begin.")
    if uploaded_file is not None:
        st.error(error_msg)
else:
    # 1. Dataset Overview
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">1. Dataset Overview</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">High-level information about your uploaded dataset.</div>',
            unsafe_allow_html=True,
        )

        n_rows, n_cols = df.shape
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f'<div class="pill"><span class="pill-dot-green"></span>{n_rows} rows</div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f'<div class="pill"><span class="pill-dot-cyan"></span>{n_cols} columns</div>',
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                '<div class="pill"><span class="pill-dot-orange"></span>'
                f'{df.isna().sum().sum()} missing values</div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Sample Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    overview_md = f"- Rows: **{n_rows}**\n- Columns: **{n_cols}**\n- Total missing values: **{df.isna().sum().sum()}**"

    # 2. Column Summary
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">2. Column Summary</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Data types and missing value counts per column.</div>',
            unsafe_allow_html=True,
        )

        col_summary = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "missing": df.isna().sum(),
                "missing_pct": (df.isna().sum() / len(df) * 100).round(2),
            }
        )
        st.dataframe(col_summary, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    column_md = col_summary.to_markdown()

    # 3. Descriptive Statistics & Charts
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">3. Descriptive Statistics & Charts</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Quick stats and visualizations for numeric columns.</div>',
            unsafe_allow_html=True,
        )

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            stats = df[numeric_cols].describe().T
            st.markdown("#### Summary Statistics")
            st.dataframe(stats, use_container_width=True)

            st.markdown("#### Quick Charts")
            chart_col = st.selectbox("Select a numeric column for distribution plot", numeric_cols)
            st.bar_chart(df[chart_col].value_counts().sort_index(), use_container_width=True)
        else:
            st.info("No numeric columns detected; skipping numeric stats and charts.")

        st.markdown("</div>", unsafe_allow_html=True)

    stats_md = stats.to_markdown() if numeric_cols else "No numeric columns; stats not available."

    # 4. Simple Anomaly Detection
    anomalies = detect_anomalies(df)
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">4. Simple Anomaly Detection</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Row-level anomalies based on z-scores (> 3.0) across numeric columns.</div>',
            unsafe_allow_html=True,
        )

        if anomalies is not None and len(anomalies) > 0:
            st.markdown(f"Detected **{len(anomalies)}** potential anomalous rows.")
            st.dataframe(anomalies.head(20), use_container_width=True)
            st.caption("Showing first 20 anomalous rows (if more exist).")
            anomalies_md = f"Detected **{len(anomalies)}** anomalous rows based on z-score threshold 3.0."
        else:
            st.info("No strong anomalies detected with the simple z-score heuristic.")
            anomalies_md = "No strong anomalies detected with the simple z-score heuristic."

        st.markdown("</div>", unsafe_allow_html=True)

    # 5. Suggested Features / Models
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">5. Suggested Features / Models</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Heuristic suggestions based on the shape and types of your data.</div>',
            unsafe_allow_html=True,
        )
        feature_md = suggest_features_and_models(df)
        st.markdown(feature_md)
        st.markdown("</div>", unsafe_allow_html=True)

    # 6. AI Narrative Interpretation
    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">6. AI Narrative Interpretation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">'
            "Let an LLM summarize your dataset, highlight patterns, and suggest next analytical steps."
            "</div>",
            unsafe_allow_html=True,
        )

        run_ai = st.button("✨ Run AI Narrative Interpretation")
        if "narrative_result" not in st.session_state:
            st.session_state["narrative_result"] = None

        if run_ai:
            with st.spinner("Calling OpenAI to generate narrative..."):
                narrative = run_ai_narrative(df, openai_api_key, model_name)
                st.session_state["narrative_result"] = narrative

        if st.session_state.get("narrative_result"):
            st.markdown(st.session_state["narrative_result"])
            narrative_md = st.session_state["narrative_result"]
        else:
            narrative_md = "AI narrative not generated yet."

        st.markdown("</div>", unsafe_allow_html=True)

    # 7. Download full analysis as Markdown
    report_md = build_markdown_report(
        df=df,
        overview_md=overview_md,
        column_md=column_md,
        stats_md=stats_md,
        anomalies_md=anomalies_md,
        feature_md=feature_md,
        narrative_md=narrative_md,
    )

    st.markdown("### 📥 Download Full Analysis")
    st.download_button(
        label="Download analysis as Markdown",
        data=report_md,
        file_name="aza_data_explorer_report.md",
        mime="text/markdown",
    )

# --------------#
# Footer        #
# --------------#
st.markdown('<div class="aza-footer">', unsafe_allow_html=True)
footer_left, footer_right = st.columns([3, 1])

with footer_left:
    st.markdown(
        """
        <div class="aza-footer-text">
            Built at <span class="aza-footer-highlight">Aza-Labs</span>.  
            Explore your data, surface insights, and turn analysis into action.
        </div>
        """,
        unsafe_allow_html=True,
    )

with footer_right:
    try:
        st.image(LOGO_PATH, width=70)
    except Exception:
        st.caption("Add your logo file as 'aza_labs.png' to show it here →")

st.markdown("</div>", unsafe_allow_html=True)
