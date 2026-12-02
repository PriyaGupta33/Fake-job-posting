"""
JobGuard AI
Indian Job Fraud Detection System Using Machine Learning and NLP

Run:
streamlit run app.py
"""

from pathlib import Path
import io
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.sparse import hstack, csr_matrix

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# =====================================================
# CONFIGURATION
# =====================================================

APP_NAME = "JobGuard AI"
APP_TAGLINE = "Smarter Job Search. Safer Opportunities."
APP_VERSION = "v1.0.0"

BASE = Path(__file__).resolve().parent

DATA_FILE = BASE / "processed_indian_jobs.csv"
MODEL_FILE = BASE / "code2_best_job_fraud_model.pkl"
RESULTS_FILE = BASE / "code2_model_comparison.csv"
PREDICTIONS_FILE = BASE / "code2_best_predictions.csv"
HISTORY_FILE = BASE / "prediction_history.csv"

st.set_page_config(
    page_title=f"{APP_NAME} | Indian Job Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PURPLE = "#8054D6"
BRIGHT_PURPLE = "#A16BEA"
LAVENDER = "#C6A9FF"
BG = "#100D1D"
BG_2 = "#171329"
SIDEBAR = "#17112B"
CARD = "#231B39"
TEXT = "#F7F2FF"
MUTED = "#B9A9D8"
SUCCESS = "#36C98F"
WARNING = "#F2B84B"
DANGER = "#F06478"

CHART_COLORS = [
    "#3A2766",
    "#5A3B99",
    "#8054D6",
    "#A16BEA",
    "#C6A9FF"
]


# =====================================================
# DESIGN SYSTEM
# =====================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --bg: {BG};
    --bg-2: {BG_2};
    --sidebar: {SIDEBAR};
    --card: {CARD};
    --purple: {PURPLE};
    --bright: {BRIGHT_PURPLE};
    --lavender: {LAVENDER};
    --text: {TEXT};
    --muted: {MUTED};
    --success: {SUCCESS};
    --warning: {WARNING};
    --danger: {DANGER};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif !important;
    background: var(--bg) !important;
    color: var(--text) !important;
}}

.stApp {{
    background: var(--bg) !important;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

.block-container {{
    max-width: 1500px;
    padding: 1.5rem 2rem 3rem 2rem;
}}

[data-testid="stSidebar"] {{
    background: var(--sidebar) !important;
    border-right: 1px solid rgba(198,169,255,0.12);
}}

[data-testid="stSidebar"] * {{
    color: var(--text) !important;
}}

.brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
}}

.brand-icon {{
    width: 46px;
    height: 46px;
    border-radius: 14px;
    background: linear-gradient(135deg, var(--purple), var(--bright));
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
}}

.brand-name {{
    font-size: 1.28rem;
    font-weight: 800;
    letter-spacing: -0.4px;
}}

.brand-sub {{
    font-size: 0.62rem;
    letter-spacing: 1.1px;
    color: var(--muted);
    font-weight: 700;
    text-transform: uppercase;
}}

.sidebar-heading {{
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.6rem;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {{
    gap: 6px !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(198,169,255,0.10);
    border-radius: 15px;
    padding: 15px 16px !important;
    margin-bottom: 9px !important;
    transition: 0.22s ease;
    cursor: pointer;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: rgba(128,84,214,0.16);
    border-color: rgba(161,107,234,0.45);
    transform: translateX(3px);
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {{
    background: linear-gradient(
        135deg,
        rgba(128,84,214,0.30),
        rgba(161,107,234,0.18)
    );
    border-color: rgba(161,107,234,0.55);
    box-shadow: 0 10px 25px rgba(128,84,214,0.18);
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {{
    font-size: 1rem !important;
    font-weight: 650 !important;
    color: var(--text) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] p {{
    color: #FFFFFF !important;
    font-weight: 800 !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {{
    display: none !important;
}}

.hero {{
    background:
        radial-gradient(circle at 15% 20%, rgba(128,84,214,0.30), transparent 45%),
        linear-gradient(120deg, #171129 0%, #241A44 55%, #3A2766 100%);
    border: 1px solid rgba(198,169,255,0.16);
    border-radius: 24px;
    padding: 2.3rem 2.5rem;
    margin-bottom: 1.7rem;
}}

.hero-pill {{
    display: inline-block;
    background: rgba(198,169,255,0.10);
    border: 1px solid rgba(198,169,255,0.20);
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--lavender);
    margin-bottom: 0.9rem;
}}

.hero h1 {{
    font-size: 2.35rem;
    font-weight: 800;
    margin: 0.35rem 0 0.6rem 0;
    letter-spacing: -0.9px;
}}

.hero p {{
    color: var(--muted);
    font-size: 1rem;
    max-width: 900px;
    margin-bottom: 1.4rem;
}}

.hero-button {{
    display: inline-block;
    background: linear-gradient(135deg, var(--purple), var(--bright));
    color: white !important;
    padding: 0.85rem 1.5rem;
    border-radius: 13px;
    font-weight: 800;
    font-size: 0.98rem;
    text-decoration: none !important;
    box-shadow: 0 14px 30px rgba(128,84,214,0.28);
}}

.kpi {{
    background: var(--card);
    border: 1px solid rgba(198,169,255,0.12);
    border-radius: 20px;
    padding: 1.35rem;
    height: 100%;
    transition: 0.25s ease;
}}

.kpi:hover {{
    transform: translateY(-3px);
    border-color: rgba(161,107,234,0.35);
}}

.kpi-label {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.85px;
    text-transform: uppercase;
    color: var(--muted);
}}

.kpi-value {{
    font-size: 2rem;
    font-weight: 800;
    margin: 0.4rem 0 0.25rem 0;
}}

.kpi-note {{
    font-size: 0.8rem;
    color: var(--muted);
}}

.page-title {{
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 0.25rem;
}}

.page-sub {{
    color: var(--muted);
    margin-bottom: 1.5rem;
}}

.section {{
    background: var(--card);
    border: 1px solid rgba(198,169,255,0.12);
    border-radius: 20px;
    padding: 1.4rem;
    margin-bottom: 1.3rem;
}}

.section-title {{
    font-size: 1.1rem;
    font-weight: 750;
    margin-bottom: 0.2rem;
}}

.section-sub {{
    color: var(--muted);
    font-size: 0.86rem;
    margin-bottom: 1rem;
}}

.chart-card {{
    background: var(--card);
    border: 1px solid rgba(198,169,255,0.12);
    border-radius: 20px;
    padding: 1.3rem;
    margin-bottom: 1.2rem;
}}

.chart-title {{
    font-size: 1.03rem;
    font-weight: 750;
    margin-bottom: 0.15rem;
}}

.chart-sub {{
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 0.9rem;
}}

.stTextInput > div > div > input,
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stTextArea > div > div > textarea {{
    min-height: 48px !important;
    border-radius: 13px !important;
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(198,169,255,0.18) !important;
    color: var(--text) !important;
    font-size: 0.95rem !important;
}}

.stTextInput > div > div > input::placeholder {{
    color: #8E7FAE !important;
}}

.stTextInput > div > div > input:focus,
.stSelectbox > div > div:focus,
.stMultiSelect > div > div:focus,
.stTextArea > div > div > textarea:focus {{
    border-color: var(--purple) !important;
    box-shadow: 0 0 0 3px rgba(128,84,214,0.18) !important;
}}

.big-button > button {{
    width: 100%;
    min-height: 56px !important;
    background: linear-gradient(135deg, var(--purple) 0%, var(--bright) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 15px !important;
    font-size: 1.02rem !important;
    font-weight: 800 !important;
    box-shadow: 0 14px 30px rgba(128,84,214,0.30) !important;
    transition: 0.25s ease;
}}

.big-button > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 18px 38px rgba(128,84,214,0.42) !important;
}}

.secondary-button > button {{
    width: 100%;
    min-height: 50px !important;
    background: rgba(128,84,214,0.12) !important;
    color: var(--text) !important;
    border: 1px solid rgba(198,169,255,0.25) !important;
    border-radius: 13px !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
}}

.secondary-button > button:hover {{
    background: rgba(128,84,214,0.20) !important;
}}

.result-genuine {{
    background: rgba(54,201,143,0.10);
    border: 1px solid rgba(54,201,143,0.35);
    border-left: 6px solid var(--success);
    border-radius: 18px;
    padding: 1.5rem;
}}

.result-fraud {{
    background: rgba(240,100,120,0.10);
    border: 1px solid rgba(240,100,120,0.35);
    border-left: 6px solid var(--danger);
    border-radius: 18px;
    padding: 1.5rem;
}}

.result-title {{
    font-size: 1.45rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}}

.chip {{
    display: inline-block;
    background: rgba(198,169,255,0.10);
    border: 1px solid rgba(198,169,255,0.18);
    color: var(--text);
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 650;
    margin: 0.22rem 0.3rem 0.22rem 0;
}}

.chip-danger {{
    background: rgba(240,100,120,0.12);
    border-color: rgba(240,100,120,0.30);
}}

.chip-success {{
    background: rgba(54,201,143,0.12);
    border-color: rgba(54,201,143,0.30);
}}

.chip-warning {{
    background: rgba(242,184,75,0.12);
    border-color: rgba(242,184,75,0.30);
}}

.disclaimer {{
    background: rgba(242,184,75,0.08);
    border: 1px solid rgba(242,184,75,0.25);
    border-radius: 16px;
    padding: 1.1rem 1.2rem;
    color: var(--text);
    font-size: 0.86rem;
    line-height: 1.55;
    margin: 1.2rem 0;
}}

.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 0.32rem 0.75rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 0.45rem;
}}

.status-connected {{
    background: rgba(54,201,143,0.12);
    color: var(--success);
}}

.status-synthetic {{
    background: rgba(242,184,75,0.12);
    color: var(--warning);
}}

.footer {{
    margin-top: 2.8rem;
    color: var(--muted);
    font-size: 0.8rem;
    text-align: center;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid rgba(198,169,255,0.12);
    border-radius: 16px;
    overflow: hidden;
}}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DATA AND MODEL
# =====================================================

@st.cache_data
def load_csv(path, modified):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


missing_files = []

for file in [DATA_FILE, MODEL_FILE, RESULTS_FILE]:
    if not file.exists():
        missing_files.append(file.name)

if missing_files:
    st.error(
        "Required project files are missing: "
        + ", ".join(missing_files)
    )

    st.info(
        "Ensure processed_indian_jobs.csv, "
        "code2_best_job_fraud_model.pkl and "
        "code2_model_comparison.csv are in the same folder as app.py."
    )

    st.stop()


data = load_csv(
    str(DATA_FILE),
    DATA_FILE.stat().st_mtime_ns
)

model_results = load_csv(
    str(RESULTS_FILE),
    RESULTS_FILE.stat().st_mtime_ns
)

bundle = load_model(
    str(MODEL_FILE),
    MODEL_FILE.stat().st_mtime_ns
)

model = bundle["model"]
tfidf = bundle["tfidf"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

model_name = model.__class__.__name__

if "full_text" not in data.columns:
    text_columns = [
        column for column in [
            "title", "company", "location", "salary",
            "description", "requirements", "contact"
        ] if column in data.columns
    ]

    data["full_text"] = data[text_columns].astype(str).agg(
        " ".join, axis=1
    ).str.lower()


# =====================================================
# FEATURE ENGINEERING
# =====================================================

KEYWORDS = {
    "has_fee": [
        "registration fee", "consultancy charges", "processing fee",
        "training fee", "placement fee", "payment required"
    ],
    "has_upfront_payment": [
        "pay before joining", "advance payment", "upfront payment",
        "pay first", "deposit fee"
    ],
    "has_guarantee": [
        "guaranteed job", "job guarantee", "100% placement",
        "placement guarantee", "guaranteed placement"
    ],
    "has_mnc_claim": [
        "mnc", "fortune 500", "top companies", "multinational company"
    ],
    "has_urgent_hiring": [
        "urgent hiring", "immediate joining", "limited seats", "apply immediately"
    ],
    "has_no_experience": [
        "no experience", "freshers", "fresher", "experience not required"
    ],
    "has_aadhaar_pan": [
        "aadhaar", "aadhar", "pan card", "passport", "kyc"
    ],
    "has_bank_details": [
        "bank details", "bank account", "ifsc", "upi", "debit card"
    ],
    "has_whatsapp": [
        "whatsapp", "wa.me"
    ]
}

FLAG_LABELS = {
    "has_fee": "Fee or payment request",
    "has_upfront_payment": "Upfront payment demand",
    "has_guarantee": "Guaranteed placement claim",
    "has_mnc_claim": "MNC or top-company claim",
    "has_urgent_hiring": "Urgency pressure",
    "has_no_experience": "No-experience emphasis",
    "has_aadhaar_pan": "Sensitive identity request",
    "has_bank_details": "Bank or UPI details requested",
    "has_whatsapp": "WhatsApp-only contact",
    "has_personal_email": "Personal email used for recruitment",
    "has_phone_number": "Ten-digit phone number detected",
    "has_high_salary_claim": "High salary claim for low-skill role"
}

HIGH_SEVERITY = {
    "has_fee",
    "has_upfront_payment",
    "has_guarantee",
    "has_aadhaar_pan",
    "has_bank_details",
    "has_high_salary_claim"
}


def build_features(job):

    title = str(job.get("title", ""))
    company = str(job.get("company", ""))
    location = str(job.get("location", ""))
    salary = str(job.get("salary", ""))
    description = str(job.get("description", ""))
    requirements = str(job.get("requirements", ""))
    contact = str(job.get("contact", ""))

    full_text = " ".join([
        title, company, location, salary,
        description, requirements, contact
    ]).lower()

    letters = [
        character for character in description
        if character.isalpha()
    ]

    uppercase_ratio = 0

    if letters:
        uppercase_ratio = sum(
            character.isupper()
            for character in letters
        ) / len(letters)

    amounts = [
        int(value.replace(",", ""))
        for value in re.findall(r"\d[\d,]*", salary)
    ]

    if amounts:
        salary_min = min(amounts)
        salary_max = max(amounts)
    else:
        salary_min = 0
        salary_max = 0

    monthly_salary = int(
        bool(
            re.search(
                r"month|monthly|per month|/month",
                salary,
                re.I
            )
        )
    )

    low_skill_job = bool(
        re.search(
            r"data entry|tele.?caller|work from home|typing|form filling",
            title,
            re.I
        )
    )

    features = {
        "desc_length": len(description),
        "word_count": len(description.split()),
        "exclamation_count": description.count("!"),
        "uppercase_ratio": round(uppercase_ratio, 4),
        "has_personal_email": int(
            bool(
                re.search(
                    r"@(gmail|yahoo|outlook|hotmail)\.",
                    contact,
                    re.I
                )
            )
        ),
        "has_phone_number": int(
            bool(re.search(r"\b\d{10}\b", contact))
        ),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_range_width": salary_max - salary_min,
        "salary_monthly": monthly_salary,
        "salary_lpa": int(
            bool(
                re.search(
                    r"lpa|lakhs|lakh|per annum",
                    salary,
                    re.I
                )
            )
        ),
        "has_high_salary_claim": int(
            monthly_salary and salary_max >= 50000 and low_skill_job
        )
    }

    for keyword, phrases in KEYWORDS.items():
        features[keyword] = int(
            any(
                phrase in full_text
                for phrase in phrases
            )
        )

    structured = pd.DataFrame(
        [[features.get(column, 0) for column in feature_columns]],
        columns=feature_columns
    )

    structured = structured.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return full_text, structured, features


def run_prediction(job):

    full_text, structured, features = build_features(job)

    text_matrix = tfidf.transform([full_text])
    structured_matrix = scaler.transform(structured)

    final_matrix = hstack([
        text_matrix,
        csr_matrix(structured_matrix)
    ]).tocsr()

    prediction = int(model.predict(final_matrix)[0])

    probability = None
    decision_score = None

    if hasattr(model, "predict_proba"):
        probability = float(
            model.predict_proba(final_matrix)[0][1]
        )

    elif hasattr(model, "decision_function"):
        decision_score = float(
            np.ravel(
                model.decision_function(final_matrix)
            )[0]
        )

    return prediction, probability, decision_score, features


def get_detected_flags(features):

    detected = []
    not_detected = []

    for keyword, label in FLAG_LABELS.items():
        value = features.get(keyword, 0)

        if value == 1:
            severity = "chip-danger" if keyword in HIGH_SEVERITY else "chip-warning"
            detected.append((label, severity))
        else:
            not_detected.append(label)

    return detected, not_detected


# =====================================================
# PREDICTION HISTORY
# =====================================================

def save_prediction_history(record):

    history = pd.DataFrame([record])

    if HISTORY_FILE.exists():
        existing = pd.read_csv(HISTORY_FILE)
        history = pd.concat(
            [existing, history],
            ignore_index=True
        )

    history.to_csv(HISTORY_FILE, index=False)


def load_prediction_history():

    if not HISTORY_FILE.exists():
        return pd.DataFrame()

    history = pd.read_csv(HISTORY_FILE)

    if history.empty:
        return history

    if "analysed_at" in history.columns:
        history["analysed_at"] = pd.to_datetime(
            history["analysed_at"],
            errors="coerce"
        )

        history = history.sort_values(
            "analysed_at",
            ascending=False
        )

    return history


# =====================================================
# PDF REPORT
# =====================================================

def create_pdf_report(job, prediction, probability, decision_score, features):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph(
            f"<b>{APP_NAME}</b>",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            "Indian Job Fraud Detection System Using Machine Learning and Natural Language Processing",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 16))

    classification = (
        "POTENTIALLY FRAUDULENT"
        if prediction == 1
        else "CLASSIFIED AS GENUINE"
    )

    report_rows = [
        ["Analysis date and time", datetime.now().strftime("%d %b %Y, %I:%M %p")],
        ["Job title", job.get("title", "Not provided")],
        ["Company", job.get("company", "Not provided")],
        ["Location", job.get("location", "Not provided")],
        ["Salary details", job.get("salary", "Not provided")],
        ["Model classification", classification],
        ["Model name", model_name]
    ]

    if probability is not None:
        report_rows.append(
            ["Model probability", f"{probability:.4f}"]
        )

    if decision_score is not None:
        report_rows.append(
            ["Model decision score", f"{decision_score:.4f}"]
        )

    table = Table(
        report_rows,
        colWidths=[55 * mm, 110 * mm]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F3EFFA")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9BCE4")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "<b>Detected Indicators</b>",
            styles["Heading2"]
        )
    )

    detected, _ = get_detected_flags(features)

    if detected:
        for label, _ in detected:
            elements.append(
                Paragraph(
                    f"• {label}",
                    styles["Normal"]
                )
            )

    else:
        elements.append(
            Paragraph(
                "No major keyword-based risk indicators were detected.",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "<b>Important Limitations</b>",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "This report provides an experimental machine-learning classification. "
            "It does not verify employers, investigate fraud, or prove that a job "
            "advertisement is fraudulent. The current dataset is synthetic and the "
            "model has not been independently validated on representative real-world "
            "job advertisements.",
            styles["Normal"]
        )
    )

    document.build(elements)
    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# UI HELPERS
# =====================================================

def style_chart(fig, height=420):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, sans-serif",
            color=MUTED
        ),
        title_font=dict(
            color=TEXT,
            size=17
        ),
        margin=dict(
            l=30,
            r=30,
            t=70,
            b=50
        ),
        legend=dict(
            orientation="h",
            y=1.15,
            x=0
        )
    )

    fig.update_xaxes(
        showgrid=False,
        gridcolor="rgba(198,169,255,0.08)",
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="rgba(198,169,255,0.10)",
        zeroline=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


def page_header(title, subtitle):

    st.markdown(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div>',
        unsafe_allow_html=True
    )


def chart_card(title, subtitle):

    st.markdown(
        f"""
        <div class="chart-card">
            <div class="chart-title">{title}</div>
            <div class="chart-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def download_csv(dataframe, filename):

    buffer = io.BytesIO()
    dataframe.to_csv(buffer, index=False)

    with st.container():
        st.markdown(
            '<div class="secondary-button">',
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download CSV Report",
            data=buffer.getvalue(),
            file_name=filename,
            mime="text/csv",
            use_container_width=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


# =====================================================
# SIDEBAR NAVIGATION AND FILTERS
# =====================================================

NAV_ITEMS = [
    ("🏠", "Dashboard Overview"),
    ("🤖", "Fraud Prediction"),
    ("🗂", "Dataset Explorer"),
    ("📊", "Feature Analysis"),
    ("📈", "Model Performance"),
    ("🕘", "Prediction History"),
    ("ℹ️", "About Project")
]

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🛡️</div>
        <div>
            <div class="brand-name">JOBGUARD AI</div>
            <div class="brand-sub">Indian Job Fraud Detection</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Main Menu</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [item[1] for item in NAV_ITEMS],
        format_func=lambda selected: next(
            f"{icon}  {label}"
            for icon, label in NAV_ITEMS
            if label == selected
        ),
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Global Filters</div>',
        unsafe_allow_html=True
    )

    search_text = st.text_input(
        "Search",
        placeholder="Search job title, company or description..."
    )

    if "label" in data.columns:
        label_filter = st.selectbox(
            "Job classification",
            [
                "All records",
                "Genuine-labelled",
                "Fraudulent-labelled"
            ]
        )
    else:
        label_filter = "All records"

    if "location" in data.columns:
        locations = ["All locations"] + sorted(
            data["location"].dropna().astype(str).unique().tolist()
        )

        location_filter = st.selectbox(
            "Location",
            locations
        )
    else:
        location_filter = "All locations"

    if "building_type" in data.columns:
        building_types = ["All building types"] + sorted(
            data["building_type"].dropna().astype(str).unique().tolist()
        )

        building_filter = st.selectbox(
            "Building type",
            building_types
        )
    else:
        building_filter = "All building types"

    keyword_filter = st.selectbox(
        "Fraud indicator",
        [
            "All indicators",
            "Fee or payment request",
            "Upfront payment demand",
            "Guaranteed placement claim",
            "Urgency pressure",
            "Sensitive identity request",
            "Bank or UPI details requested",
            "WhatsApp-only contact"
        ]
    )

    record_limit = st.select_slider(
        "Records to display",
        options=[25, 50, 100, 250, 500],
        value=50
    )

    apply_filters = st.button(
        "Apply Filters",
        use_container_width=True
    )

    reset_filters = st.button(
        "Reset Filters",
        use_container_width=True
    )

    st.divider()

    st.markdown(
        '<span class="status-pill status-connected">● Model Connected</span>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<span class="status-pill status-synthetic">● Synthetic Dataset</span>',
        unsafe_allow_html=True
    )

    st.divider()

    st.caption(f"Application version: {APP_VERSION}")
    st.caption("Built with Python, Streamlit and Scikit-learn")


# Apply global filters
filtered = data.copy()

if search_text:
    filtered = filtered[
        filtered["full_text"].astype(str)
        .str.contains(search_text, case=False, na=False)
    ]

if "label" in filtered.columns:
    if label_filter == "Genuine-labelled":
        filtered = filtered[filtered["label"] == 0]

    elif label_filter == "Fraudulent-labelled":
        filtered = filtered[filtered["label"] == 1]

if "location" in filtered.columns and location_filter != "All locations":
    filtered = filtered[
        filtered["location"].astype(str)
        == location_filter
    ]

if "building_type" in filtered.columns and building_filter != "All building types":
    filtered = filtered[
        filtered["building_type"].astype(str)
        == building_filter
    ]

if keyword_filter != "All indicators":

    keyword_map = {
        "Fee or payment request": "has_fee",
        "Upfront payment demand": "has_upfront_payment",
        "Guaranteed placement claim": "has_guarantee",
        "Urgency pressure": "has_urgent_hiring",
        "Sensitive identity request": "has_aadhaar_pan",
        "Bank or UPI details requested": "has_bank_details",
        "WhatsApp-only contact": "has_whatsapp"
    }

    selected_keyword = keyword_map[keyword_filter]

    keyword_pattern = "|".join(
        re.escape(phrase)
        for phrase in KEYWORDS[selected_keyword]
    )

    filtered = filtered[
        filtered["full_text"].astype(str)
        .str.contains(
            keyword_pattern,
            case=False,
            regex=True,
            na=False
        )
    ]


# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    total_records = len(filtered)
    has_label = "label" in filtered.columns

    genuine_records = int(
        (filtered["label"] == 0).sum()
    ) if has_label else 0

    fraudulent_records = int(
        (filtered["label"] == 1).sum()
    ) if has_label else 0

    total_models = len(model_results)

    st.markdown(f"""
    <div class="hero">
        <div class="hero-pill">AI-Powered Job Fraud Detection</div>
        <h1>Welcome to JobGuard AI</h1>
        <p>An intelligent job advertisement analysis platform powered by Machine Learning and Natural Language Processing.</p>
        <a class="hero-button" href="#analyse-a-job-advertisement">Analyse a Job Advertisement</a>
    </div>
    """, unsafe_allow_html=True)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-label">Total Job Records</div>
            <div class="kpi-value">{total_records:,}</div>
            <div class="kpi-note">Available advertisements</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-label">Genuine-Labelled Jobs</div>
            <div class="kpi-value" style="color:{SUCCESS}">{genuine_records:,}</div>
            <div class="kpi-note">Label = 0</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-label">Fraudulent-Labelled Jobs</div>
            <div class="kpi-value" style="color:{DANGER}">{fraudulent_records:,}</div>
            <div class="kpi-note">Label = 1</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-label">Machine Learning Models</div>
            <div class="kpi-value" style="color:{BRIGHT_PURPLE}">{total_models}</div>
            <div class="kpi-note">Evaluated classifiers</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # -------------------------------------------------
    # ACTUAL VS PREDICTED LINE GRAPH
    # -------------------------------------------------

    chart_card(
        "Actual vs Predicted Classification",
        "One clean line graph comparing actual labels with model predictions from the saved test predictions."
    )

    if PREDICTIONS_FILE.exists():

        predictions = pd.read_csv(PREDICTIONS_FILE)

        if {"label", "prediction"}.issubset(predictions.columns):

            predictions = predictions[
                ["label", "prediction"]
            ].apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            if predictions.empty:
                st.info(
                    "No valid prediction records are available."
                )

            else:
                record_count = st.slider(
                    "Number of test records",
                    min_value=10,
                    max_value=len(predictions),
                    value=min(50, len(predictions)),
                    step=5
                )

                comparison = predictions.head(
                    record_count
                ).reset_index(drop=True)

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=comparison.index + 1,
                        y=comparison["label"],
                        mode="lines",
                        name="Actual",
                        line=dict(
                            color=SUCCESS,
                            width=4,
                            shape="linear"
                        ),
                        hovertemplate=(
                            "Record %{x}<br>"
                            "Actual: %{y}<extra></extra>"
                        )
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=comparison.index + 1,
                        y=comparison["prediction"],
                        mode="lines",
                        name="Predicted",
                        line=dict(
                            color=BRIGHT_PURPLE,
                            width=4,
                            dash="dash",
                            shape="linear"
                        ),
                        hovertemplate=(
                            "Record %{x}<br>"
                            "Predicted: %{y}<extra></extra>"
                        )
                    )
                )

                fig.update_layout(
                    title="Actual vs Predicted Job Classification",
                    xaxis_title="Test Record",
                    yaxis_title="Classification",
                    yaxis=dict(
                        tickmode="array",
                        tickvals=[0, 1],
                        ticktext=["Genuine", "Fraudulent"],
                        range=[-0.25, 1.25]
                    ),
                    legend=dict(
                        orientation="h",
                        y=1.15,
                        x=0
                    ),
                    hovermode="x unified"
                )

                style_chart(fig, 500)

                correct = int(
                    (
                        comparison["label"]
                        == comparison["prediction"]
                    ).sum()
                )

                sample_accuracy = correct / len(comparison) * 100

                st.markdown(f"""
                <div class="disclaimer">
                    In the displayed <b>{len(comparison)}</b> test records, the model matched
                    the actual label in <b>{correct}</b> cases
                    (<b>{sample_accuracy:.1f}%</b>). This is a sample-level comparison and not a
                    replacement for the full held-out evaluation metrics.
                </div>
                """, unsafe_allow_html=True)

        else:
            st.info(
                "The predictions file must contain `label` and `prediction` columns."
            )

    else:
        st.info(
            "Create `code2_best_predictions.csv` in Code 2 to display the "
            "Actual vs Predicted comparison graph."
        )

    # -------------------------------------------------
    # IMPORTANT FRAUD GRAPHS
    # -------------------------------------------------

    st.markdown("### Important Fraud Insights")

    graph1, graph2 = st.columns(2, gap="large")

    with graph1:
        chart_card(
            "Genuine vs Fraudulent Jobs",
            "Distribution of labels in the selected dataset."
        )

        if has_label:
            label_chart = pd.DataFrame({
                "Label": [
                    "Genuine-labelled",
                    "Fraudulent-labelled"
                ],
                "Records": [
                    genuine_records,
                    fraudulent_records
                ]
            })

            fig = px.pie(
                label_chart,
                names="Label",
                values="Records",
                hole=0.65,
                color="Label",
                color_discrete_map={
                    "Genuine-labelled": SUCCESS,
                    "Fraudulent-labelled": DANGER
                }
            )

            fig.update_traces(
                textinfo="label+percent+value",
                pull=[0, 0.07]
            )

            style_chart(fig, 400)

        else:
            st.info(
                "The dataset does not contain a `label` column."
            )

    with graph2:
        chart_card(
            "Top Fraud Signals",
            "Most frequent suspicious indicators in the selected records."
        )

        signal_counts = []

        for keyword, phrases in KEYWORDS.items():
            pattern = "|".join(
                re.escape(phrase)
                for phrase in phrases
            )

            count = int(
                filtered["full_text"].astype(str)
                .str.contains(
                    pattern,
                    case=False,
                    regex=True,
                    na=False
                ).sum()
            )

            signal_counts.append({
                "Fraud Signal": FLAG_LABELS[keyword],
                "Records": count
            })

        signal_data = pd.DataFrame(signal_counts)
        signal_data = signal_data.sort_values(
            "Records",
            ascending=False
        ).head(8)

        fig = px.bar(
            signal_data,
            x="Records",
            y="Fraud Signal",
            orientation="h",
            color="Records",
            color_continuous_scale=CHART_COLORS,
            title="Top 8 Fraud Signals"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        style_chart(fig, 400)

    graph3, graph4 = st.columns(2, gap="large")

    with graph3:
        chart_card(
            "Salary Transparency",
            "Share of job advertisements mentioning monthly salary."
        )

        if "salary" in filtered.columns:
            salary_data = filtered.copy()

            salary_data["Monthly Salary Mentioned"] = (
                salary_data["salary"].astype(str)
                .str.contains(
                    r"month|monthly|per month|/month",
                    case=False,
                    regex=True,
                    na=False
                )
            )

            salary_summary = (
                salary_data.groupby("Monthly Salary Mentioned")
                .size()
                .reset_index(name="Records")
            )

            salary_summary["Salary Type"] = salary_summary[
                "Monthly Salary Mentioned"
            ].map({
                True: "Monthly salary mentioned",
                False: "Monthly salary not mentioned"
            })

            fig = px.pie(
                salary_summary,
                names="Salary Type",
                values="Records",
                hole=0.62,
                color="Salary Type",
                color_discrete_map={
                    "Monthly salary mentioned": BRIGHT_PURPLE,
                    "Monthly salary not mentioned": "#4B3B70"
                },
                title="Salary Transparency"
            )

            style_chart(fig, 400)

        else:
            st.info("No salary column available.")

    with graph4:
        chart_card(
            "Description Length by Label",
            "Comparison of description length between genuine and fraudulent jobs."
        )

        if "description" in filtered.columns and has_label:
            description_data = filtered.copy()
            description_data["Description Length"] = (
                description_data["description"].astype(str).str.len()
            )

            fig = px.box(
                description_data,
                x="label",
                y="Description Length",
                color="label",
                color_discrete_map={
                    0: SUCCESS,
                    1: DANGER
                },
                title="Description Length by Label"
            )

            fig.update_layout(
                xaxis=dict(
                    tickmode="array",
                    tickvals=[0, 1],
                    ticktext=["Genuine", "Fraudulent"]
                )
            )

            style_chart(fig, 400)

        else:
            st.info(
                "Description and label columns are required."
            )

    # -------------------------------------------------
    # RECENT ACTIVITY
    # -------------------------------------------------

    st.markdown("""
    <div class="section">
        <div class="section-title">Recent Activity</div>
        <div class="section-sub">Latest job advertisements analysed through JobGuard AI.</div>
    </div>
    """, unsafe_allow_html=True)

    history = load_prediction_history()

    if history.empty:
        st.info(
            "No predictions have been analysed yet. "
            "Use the Fraud Prediction page to analyse your first job advertisement."
        )

    else:
        recent = history.head(5)

        st.dataframe(
            recent[
                [
                    "analysed_at", "job_title", "company",
                    "classification", "model_name"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# FRAUD PREDICTION
# =====================================================

elif page == "Fraud Prediction":

    page_header(
        "Analyse a Job Advertisement",
        "Enter job advertisement details to receive an experimental machine-learning classification."
    )

    if "job_title" not in st.session_state:
        st.session_state.job_title = ""

    if "company_name" not in st.session_state:
        st.session_state.company_name = ""

    if "job_location" not in st.session_state:
        st.session_state.job_location = ""

    if "salary_details" not in st.session_state:
        st.session_state.salary_details = ""

    if "contact_information" not in st.session_state:
        st.session_state.contact_information = ""

    if "job_description" not in st.session_state:
        st.session_state.job_description = ""

    if "job_requirements" not in st.session_state:
        st.session_state.job_requirements = ""


    def fill_sample_job():

        st.session_state.job_title = "Data Entry Executive - Work From Home"
        st.session_state.company_name = "Global Career Solutions"
        st.session_state.job_location = "Mumbai / Remote"
        st.session_state.salary_details = "Rs. 45,000 per month"
        st.session_state.contact_information = (
            "WhatsApp: 9876543210\n"
            "Email: hr.recruitment@gmail.com"
        )
        st.session_state.job_description = (
            "We are urgently hiring data entry executives for work from home. "
            "Limited seats available. Immediate joining required. "
            "100% placement guarantee for selected candidates. "
            "High monthly salary for freshers. Apply immediately through WhatsApp."
        )
        st.session_state.job_requirements = (
            "No experience required. Freshers can apply. "
            "Basic computer knowledge required. "
            "Candidates must submit Aadhaar card and PAN card for verification. "
            "Registration fee of Rs. 999 is required before joining."
        )


    left, right = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    with left:

        st.markdown("""
        <div class="section">
            <div class="section-title">Job Information</div>
            <div class="section-sub">Provide the advertisement details exactly as displayed.</div>
        </div>
        """, unsafe_allow_html=True)

        with st.container():
            st.markdown(
                '<div class="secondary-button">',
                unsafe_allow_html=True
            )

            st.button(
                "✨ Fill Sample Job Advertisement",
                on_click=fill_sample_job,
                use_container_width=True
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            "<div style='height:0.8rem'></div>",
            unsafe_allow_html=True
        )

        job_title = st.text_input(
            "Job Title",
            value=st.session_state.job_title,
            placeholder="e.g. Data Entry Executive - Work From Home"
        )

        company_name = st.text_input(
            "Company Name",
            value=st.session_state.company_name,
            placeholder="e.g. ABC Consultants"
        )

        job_location = st.text_input(
            "Job Location",
            value=st.session_state.job_location,
            placeholder="e.g. Mumbai / Remote"
        )

        salary_details = st.text_input(
            "Salary Details",
            value=st.session_state.salary_details,
            placeholder="e.g. Rs. 45,000 per month"
        )

        contact_information = st.text_area(
            "Contact Information",
            value=st.session_state.contact_information,
            height=110,
            placeholder="Enter email address, phone number or other contact details"
        )

        job_description = st.text_area(
            "Job Description",
            value=st.session_state.job_description,
            height=190,
            placeholder="Paste the complete job description here..."
        )

        job_requirements = st.text_area(
            "Job Requirements",
            value=st.session_state.job_requirements,
            height=140,
            placeholder="Enter education, experience and skill requirements..."
        )

        with st.container():
            st.markdown(
                '<div class="big-button">',
                unsafe_allow_html=True
            )

            analyse = st.button(
                "🔍 Analyse Advertisement",
                use_container_width=True
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

    with right:

        st.markdown("""
        <div class="section">
            <div class="section-title">AI Analysis</div>
            <div class="section-sub">
                The saved model applies TF-IDF text features and structured risk features.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if analyse:

            job = {
                "title": job_title,
                "company": company_name,
                "location": job_location,
                "salary": salary_details,
                "description": job_description,
                "requirements": job_requirements,
                "contact": contact_information
            }

            if not job_title.strip() or not job_description.strip():
                st.warning(
                    "Job title and job description are required for analysis."
                )

            else:
                with st.spinner("Analysing job advertisement..."):
                    prediction, probability, decision_score, features = run_prediction(job)

                detected, not_detected = get_detected_flags(features)

                if prediction == 1:
                    result_class = "result-fraud"
                    result_title = "POTENTIALLY FRAUDULENT"
                    result_color = DANGER
                else:
                    result_class = "result-genuine"
                    result_title = "CLASSIFIED AS GENUINE"
                    result_color = SUCCESS

                st.markdown(f"""
                <div class="{result_class}">
                    <div class="result-title" style="color:{result_color}">
                        {result_title}
                    </div>
                    <div style="color:{MUTED}">
                        Model: <b>{model_name}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if probability is not None:
                    st.metric(
                        "Model Probability",
                        f"{probability * 100:.1f}%",
                        help=(
                            "Probability assigned by the model to the fraudulent class. "
                            "This is a model output, not proof of fraud."
                        )
                    )

                elif decision_score is not None:
                    st.metric(
                        "Model Decision Score",
                        f"{decision_score:.4f}",
                        help=(
                            "This is a raw SVM decision score, not a confidence percentage."
                        )
                    )

                st.markdown("#### Detected Indicators")

                if detected:
                    for label, severity in detected:
                        st.markdown(
                            f'<span class="chip {severity}">⚠️ {label}</span>',
                            unsafe_allow_html=True
                        )
                else:
                    st.success(
                        "No major keyword-based risk indicators were detected."
                    )

                st.markdown("#### Indicators Not Detected")

                for label in not_detected:
                    st.markdown(
                        f'<span class="chip">✓ {label}</span>',
                        unsafe_allow_html=True
                    )

                st.markdown("#### Safety Guidance")

                if prediction == 1:
                    st.error(
                        "Do not pay any fee, share OTPs, bank details, UPI IDs, "
                        "Aadhaar/PAN images or personal documents. Verify the employer "
                        "through official channels before proceeding."
                    )

                else:
                    st.success(
                        "The advertisement shows fewer obvious keyword-based risk indicators. "
                        "Still verify the employer independently before sharing sensitive information."
                    )

                st.markdown("#### Download Report")

                pdf_bytes = create_pdf_report(
                    job,
                    prediction,
                    probability,
                    decision_score,
                    features
                )

                with st.container():
                    st.markdown(
                        '<div class="secondary-button">',
                        unsafe_allow_html=True
                    )

                    st.download_button(
                        "⬇️ Download Prediction Report",
                        data=pdf_bytes,
                        file_name="jobguard_prediction_report.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True
                    )

                save_prediction_history({
                    "analysed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "job_title": job_title,
                    "company": company_name,
                    "location": job_location,
                    "salary": salary_details,
                    "classification": (
                        "Potentially Fraudulent"
                        if prediction == 1
                        else "Classified as Genuine"
                    ),
                    "model_name": model_name,
                    "probability": probability,
                    "decision_score": decision_score,
                    "detected_indicators": len(detected)
                })

        else:
            st.info(
                "Click **Fill Sample Job Advertisement** to load an example, "
                "then click **Analyse Advertisement**."
            )


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    page_header(
        "Dataset Explorer",
        "Search, filter and inspect the processed job-advertisement dataset."
    )

    total_records = len(filtered)

    genuine_records = int(
        (filtered["label"] == 0).sum()
    ) if "label" in filtered.columns else 0

    fraudulent_records = int(
        (filtered["label"] == 1).sum()
    ) if "label" in filtered.columns else 0

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Filtered Records",
        f"{total_records:,}"
    )

    k2.metric(
        "Columns",
        f"{len(filtered.columns)}"
    )

    k3.metric(
        "Genuine-Labelled",
        f"{genuine_records:,}"
    )

    k4.metric(
        "Fraudulent-Labelled",
        f"{fraudulent_records:,}"
    )

    st.markdown("""
    <div class="section">
        <div class="section-title">Filtered Dataset</div>
        <div class="section-sub">Records currently selected using the sidebar filters.</div>
    </div>
    """, unsafe_allow_html=True)

    preview_columns = [
        column for column in [
            "title", "company", "location", "salary", "label"
        ] if column in filtered.columns
    ]

    st.dataframe(
        filtered[preview_columns].head(record_limit),
        use_container_width=True,
        hide_index=True,
        height=480
    )

    download_csv(
        filtered[preview_columns],
        "jobguard_filtered_records.csv"
    )

    st.markdown("""
    <div class="disclaimer">
        The current research dataset is synthetic. The displayed statistics describe
        this dataset and do not establish real-world fraud prevalence.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FEATURE ANALYSIS
# =====================================================

elif page == "Feature Analysis":

    page_header(
        "Feature Analysis",
        "Understand the textual and structured features used by the fraud-detection model."
    )

    st.markdown("""
    <div class="section">
        <div class="section-title">Feature Engineering Overview</div>
        <div class="section-sub">
            The project combines TF-IDF text features with structured job-advertisement features.
        </div>
    </div>
    """, unsafe_allow_html=True)

    text_features, structured_features = st.columns(2)

    with text_features:
        st.markdown("""
        <div class="card">
            <div class="section-title">Text Features</div>
            <div class="section-sub">TF-IDF unigrams and bigrams, maximum 5,000 vocabulary features.</div>
            <span class="chip">TF-IDF</span>
            <span class="chip">Unigrams</span>
            <span class="chip">Bigrams</span>
            <span class="chip">Maximum 5,000 features</span>
        </div>
        """, unsafe_allow_html=True)

    with structured_features:
        st.markdown("""
        <div class="card">
            <div class="section-title">Structured Features</div>
            <div class="section-sub">Engineered numerical and indicator-based features.</div>
            <span class="chip">Description length</span>
            <span class="chip">Word count</span>
            <span class="chip">Uppercase ratio</span>
            <span class="chip">Salary range</span>
            <span class="chip">Contact indicators</span>
            <span class="chip">Payment indicators</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section">
        <div class="section-title">Risk Indicator Distribution</div>
        <div class="section-sub">
            Frequency of engineered risk indicators across the dataset.
            These are keyword and structured-feature detections, not model confidence.
        </div>
    </div>
    """, unsafe_allow_html=True)

    indicator_counts = []

    for keyword, phrases in KEYWORDS.items():
        pattern = "|".join(
            re.escape(phrase)
            for phrase in phrases
        )

        count = int(
            filtered["full_text"].astype(str)
            .str.contains(
                pattern,
                case=False,
                regex=True,
                na=False
            ).sum()
        )

        indicator_counts.append({
            "Indicator": FLAG_LABELS[keyword],
            "Records": count,
            "Share": count / len(filtered) * 100 if len(filtered) else 0
        })

    indicator_data = pd.DataFrame(indicator_counts)
    indicator_data = indicator_data.sort_values(
        "Records",
        ascending=False
    )

    fig = px.bar(
        indicator_data,
        x="Records",
        y="Indicator",
        orientation="h",
        color="Records",
        color_continuous_scale=CHART_COLORS,
        title="Risk Indicator Frequency"
    )

    fig.update_layout(
        yaxis=dict(autorange="reversed")
    )

    style_chart(fig, 520)

    st.markdown("""
    <div class="disclaimer">
        Correlation indicates statistical association and does not establish causation.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    page_header(
        "Model Performance",
        "Review evaluation results for the machine-learning classifiers trained in Code 2."
    )

    st.markdown("""
    <div class="section">
        <div class="section-title">Model Comparison</div>
        <div class="section-sub">Actual metrics loaded from code2_model_comparison.csv.</div>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    metric_column = next(
        (
            column for column in [
                "F1 Score", "F1", "f1_score",
                "Accuracy", "accuracy"
            ] if column in model_results.columns
        ),
        None
    )

    if metric_column:
        comparison = model_results.copy()
        comparison[metric_column] = pd.to_numeric(
            comparison[metric_column],
            errors="coerce"
        )

        model_column_name = next(
            (
                column for column in [
                    "Model", "model", "Model Name", "Algorithm"
                ] if column in comparison.columns
            ),
            comparison.index.astype(str)
        )

        fig = px.bar(
            comparison,
            x=metric_column,
            y=model_column_name,
            orientation="h",
            color=metric_column,
            color_continuous_scale=CHART_COLORS,
            title=f"Model Comparison by {metric_column}"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        style_chart(fig, 450)

    if PREDICTIONS_FILE.exists():
        predictions = load_csv(
            str(PREDICTIONS_FILE),
            PREDICTIONS_FILE.stat().st_mtime_ns
        )

        st.markdown("""
        <div class="section">
            <div class="section-title">Test Predictions</div>
            <div class="section-sub">Saved predictions generated during model evaluation.</div>
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            predictions,
            use_container_width=True,
            hide_index=True,
            height=400
        )

        download_csv(
            predictions,
            "jobguard_test_predictions.csv"
        )

    st.markdown("""
    <div class="disclaimer">
        The reported metrics are from a held-out split of a synthetic dataset.
        They should not be presented as proof of real-world model performance.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    page_header(
        "Prediction History",
        "Review previously analysed job advertisements. History is stored locally in CSV format."
    )

    history = load_prediction_history()

    if history.empty:
        st.info(
            "No prediction history is available yet. "
            "Analyse a job advertisement to create your first record."
        )

    else:
        search_history = st.text_input(
            "Search history",
            placeholder="Search job title, company or location"
        )

        classification_filter = st.selectbox(
            "Classification",
            [
                "All Classifications",
                "Potentially Fraudulent",
                "Classified as Genuine"
            ]
        )

        filtered_history = history.copy()

        if search_history:
            filtered_history = filtered_history[
                filtered_history.astype(str)
                .apply(
                    lambda row: row.str.contains(
                        search_history,
                        case=False,
                        na=False
                    ).any(),
                    axis=1
                )
            ]

        if classification_filter != "All Classifications":
            filtered_history = filtered_history[
                filtered_history["classification"]
                == classification_filter
            ]

        st.dataframe(
            filtered_history,
            use_container_width=True,
            hide_index=True,
            height=470
        )

        download_csv(
            filtered_history,
            "jobguard_prediction_history.csv"
        )


# =====================================================
# ABOUT PROJECT
# =====================================================

else:

    page_header(
        "About Project",
        "Indian Job Fraud Detection System Using Machine Learning and Natural Language Processing."
    )

    st.markdown("""
    <div class="section">
        <div class="section-title">Problem Statement</div>
        <div class="section-sub">
            Misleading job advertisements may contain suspicious payment requests,
            unrealistic claims or unusual contact patterns. This project explores
            machine-learning-based classification using textual and structured features.
        </div>
    </div>
    """, unsafe_allow_html=True)

    objective1, objective2, objective3 = st.columns(3)

    with objective1:
        st.markdown("""
        <div class="card">
            <div class="section-title">Prepare Data</div>
            <div class="section-sub">Clean and prepare job-advertisement records for analysis.</div>
        </div>
        """, unsafe_allow_html=True)

    with objective2:
        st.markdown("""
        <div class="card">
            <div class="section-title">Engineer Features</div>
            <div class="section-sub">Create TF-IDF text features and structured risk indicators.</div>
        </div>
        """, unsafe_allow_html=True)

    with objective3:
        st.markdown("""
        <div class="card">
            <div class="section-title">Evaluate Models</div>
            <div class="section-sub">Compare classifiers and provide an interactive prediction interface.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section">
        <div class="section-title">Project Workflow</div>
        <div class="section-sub">End-to-end machine-learning workflow used by JobGuard AI.</div>
        <div style="line-height:2">
            Synthetic Dataset<br>
            ↓<br>
            Code 1 — Data Cleaning and Feature Engineering<br>
            ↓<br>
            Processed Dataset<br>
            ↓<br>
            Code 2 — TF-IDF and Structured Feature Processing<br>
            ↓<br>
            Model Training<br>
            ↓<br>
            Model Evaluation<br>
            ↓<br>
            Saved Model Bundle<br>
            ↓<br>
            JobGuard AI Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section">
        <div class="section-title">Limitations</div>
        <div class="section-sub">Important limitations of the current implementation.</div>
        <ul>
            <li>The current dataset is synthetic.</li>
            <li>The project does not verify real employers.</li>
            <li>The model has not been independently validated on representative real-world job advertisements.</li>
            <li>No live job-portal integration is implemented.</li>
            <li>Predictions are experimental classifications, not legal or investigative conclusions.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section">
        <div class="section-title">Future Scope</div>
        <div class="section-sub">Planned improvements for a production-ready system.</div>
        <ul>
            <li>Validate using suitable real-world datasets.</li>
            <li>Improve model explainability.</li>
            <li>Add model calibration.</li>
            <li>Integrate verified employer information.</li>
            <li>Add secure user accounts and database support.</li>
            <li>Monitor model performance after deployment.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


st.markdown(f"""
<div class="footer">
    {APP_NAME} · {APP_VERSION} · {APP_TAGLINE}<br>
    Experimental machine-learning classification · Not an employer-verification service
</div>
""", unsafe_allow_html=True)