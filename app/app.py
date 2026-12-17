import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="HeartGuard AI",
    page_icon=":material/favorite:",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

# =========================================================
# SESSION STATE
# =========================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None

# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():
    lr = joblib.load(BASE_DIR / "models/uci_logistic_regression_shap.pkl")
    rf = joblib.load(BASE_DIR / "models/uci_random_forest_shap.pkl")
    data = joblib.load(BASE_DIR / "data/processed/uci_processed_data.pkl")
    return lr, rf, data["preprocessor"]


try:
    lr_model, rf_model, preprocessor = load_models()
    models_loaded = True
    model_error = None
except Exception as e:
    models_loaded = False
    model_error = str(e)

# =========================================================
# PREMIUM THEME ENGINE
# =========================================================

def logo_html(size=40):
    """Brand logo. Drop your own file at app/assets/logo.png to override the built-in SVG."""
    custom = Path(__file__).resolve().parent / "assets" / "logo.png"
    if custom.exists():
        b64 = base64.b64encode(custom.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{b64}" width="{size}" height="{size}" style="border-radius:12px;display:block;">'
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" style="display:block;">'
        '<defs><linearGradient id="hg" x1="6" y1="4" x2="42" y2="46" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#6cb8ff"/><stop offset="1" stop-color="#8b6cff"/></linearGradient></defs>'
        '<path d="M24 3.5 40.5 9.8v14.4c0 10.3-7 17.6-16.5 21.3C14.500 41.800 7.500 34.500 7.500 24.200V9.800L24 3.500Z" fill="url(#hg)"/>'
        '<path d="M24 3.5 40.5 9.8v14.4c0 10.3-7 17.6-16.5 21.3C14.500 41.800 7.500 34.500 7.500 24.200V9.800L24 3.500Z" stroke="rgba(255,255,255,.55)" stroke-width="1.2"/>'
        '<path d="M12.500 25h6l3-7 4.500 12.500 3.500-8.500 2 3h4" stroke="#fff" stroke-width="2.600" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


ICONS = {
    "models": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="3"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/><rect x="9" y="9" width="6" height="6" rx="1"/></svg>',
    "explain": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.300-4.300"/><path d="M8 11h6M11 8v6"/></svg>',
    "dataset": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.700 3.600 3 8 3s8-1.300 8-3V5"/><path d="M4 11v6c0 1.700 3.600 3 8 3s8-1.300 8-3v-6"/></svg>',
}


def apply_theme(theme):
    if theme == "Light":
        c = {
            "bg": "linear-gradient(135deg,#dfeaff 0%,#f3f0ff 50%,#e4f7f5 100%)",
            "text": "#14213d", "muted": "#53637f",
            "glass_a": "rgba(255,255,255,.55)", "glass_b": "rgba(255,255,255,.22)",
            "border": "rgba(255,255,255,.75)", "edge": "rgba(255,255,255,.95)",
            "sidebar": "rgba(255,255,255,.38)",
            "input": "rgba(255,255,255,.60)",
            "primary": "#2878e8", "secondary": "#7657e8",
            "accent": "#0f9d8f", "shadow": "rgba(40,68,120,.16)",
            "soft": "rgba(40,120,232,.10)",
            "blob1": "rgba(80,150,255,.45)", "blob2": "rgba(150,110,255,.38)", "blob3": "rgba(40,200,180,.32)",
        }
    else:
        c = {
            "bg": "radial-gradient(circle at 12% 8%,#12294a 0%,#0a1427 40%,#060c1a 100%)",
            "text": "#edf4ff", "muted": "#a3b3cf",
            "glass_a": "rgba(255,255,255,.13)", "glass_b": "rgba(255,255,255,.04)",
            "border": "rgba(255,255,255,.18)", "edge": "rgba(255,255,255,.38)",
            "sidebar": "rgba(10,20,40,.45)",
            "input": "rgba(255,255,255,.08)",
            "primary": "#5eb0ff", "secondary": "#a78bfa",
            "accent": "#3ee0c6", "shadow": "rgba(0,0,0,.40)",
            "soft": "rgba(94,176,255,.14)",
            "blob1": "rgba(60,130,255,.40)", "blob2": "rgba(140,90,255,.34)", "blob3": "rgba(30,200,180,.26)",
        }

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {{
        --text:{c["text"]};
        --muted:{c["muted"]};
        --glass:linear-gradient(135deg,{c["glass_a"]},{c["glass_b"]});
        --border:{c["border"]};
        --edge:{c["edge"]};
        --primary:{c["primary"]};
        --secondary:{c["secondary"]};
        --accent:{c["accent"]};
        --shadow:{c["shadow"]};
        --soft:{c["soft"]};
        --blur:blur(26px) saturate(180%);
    }}

    html, body, [class*="css"] {{
        font-family:'Inter',-apple-system,'Segoe UI',sans-serif;
    }}

    .stApp {{
        background:{c["bg"]};
        background-attachment:fixed;
        color:var(--text);
    }}

    /* Liquid blobs behind the glass */
    .stApp::before, .stApp::after {{
        content:"";
        position:fixed;
        border-radius:50%;
        filter:blur(70px);
        pointer-events:none;
        z-index:0;
    }}
    .stApp::before {{
        width:520px; height:520px; left:-120px; top:-100px;
        background:radial-gradient(circle,{c["blob1"]},transparent 70%);
        animation:drift1 22s ease-in-out infinite alternate;
    }}
    .stApp::after {{
        width:560px; height:560px; right:-140px; bottom:-140px;
        background:radial-gradient(circle,{c["blob2"]},transparent 70%);
        animation:drift2 26s ease-in-out infinite alternate;
    }}
    [data-testid="stAppViewContainer"]::before {{
        content:"";
        position:fixed;
        width:420px; height:420px; left:45%; top:35%;
        border-radius:50%;
        background:radial-gradient(circle,{c["blob3"]},transparent 70%);
        filter:blur(80px);
        pointer-events:none;
        z-index:0;
        animation:drift1 30s ease-in-out infinite alternate-reverse;
    }}
    @keyframes drift1 {{ from {{ transform:translate(0,0) scale(1); }} to {{ transform:translate(90px,70px) scale(1.15); }} }}
    @keyframes drift2 {{ from {{ transform:translate(0,0) scale(1); }} to {{ transform:translate(-80px,-60px) scale(1.12); }} }}

    [data-testid="stMain"], .block-container {{ position:relative; z-index:1; }}

    [data-testid="stHeader"] {{ background:transparent; }}
    [data-testid="stToolbar"] {{ right:1rem; }}

    .block-container {{
        max-width:1500px;
        padding-top:2rem;
        padding-bottom:2.5rem;
    }}

    h1,h2,h3,h4,h5 {{
        color:var(--text) !important;
        font-family:'Inter',-apple-system,'Segoe UI',sans-serif !important;
        letter-spacing:-.02em;
    }}

    p,li,label,.stMarkdown {{ color:var(--muted); }}

    /* Keep Streamlit sidebar open/close controls visible */
    [data-testid="stSidebarCollapsedControl"] {{
        display:flex !important;
        visibility:visible !important;
        opacity:1 !important;
        pointer-events:auto !important;
        z-index:999999 !important;
    }}
    [data-testid="stSidebarCollapseButton"] {{
        visibility:visible !important;
        opacity:1 !important;
    }}

    [data-testid="stSidebar"] {{
        background:{c["sidebar"]};
        border-right:1px solid var(--border);
        backdrop-filter:blur(30px) saturate(180%);
        -webkit-backdrop-filter:blur(30px) saturate(180%);
        box-shadow:inset -1px 0 0 var(--edge);
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top:1.3rem; }}
    [data-testid="stSidebar"] * {{ color:var(--text); }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color:var(--muted); }}

    /* Sidebar navigation: glass pills */
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap:8px; }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:14px;
        padding:10px 14px;
        box-shadow:inset 0 1px 0 var(--edge);
        transition:all .25s ease;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        border-color:var(--primary);
        background:var(--soft);
        transform:translateX(2px);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background:linear-gradient(135deg,var(--soft),rgba(255,255,255,.10));
        border-color:var(--primary);
        box-shadow:inset 0 1px 0 var(--edge),0 6px 20px var(--shadow);
    }}

    /* Brand */
    .brand {{ display:flex; align-items:center; gap:12px; padding:4px 2px 12px; }}
    .brand-name {{ font-family:'Inter',-apple-system,'Segoe UI',sans-serif; font-size:23px; font-weight:700; letter-spacing:-.8px; color:var(--text); line-height:1.05; }}
    .brand-sub {{ font-size:10px; letter-spacing:1.6px; text-transform:uppercase; color:var(--muted); margin-top:3px; }}

    /* Hero */
    .hero {{
        position:relative;
        overflow:hidden;
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:30px;
        padding:30px 34px;
        margin:4px 0 27px 0;
        box-shadow:inset 0 1px 0 var(--edge),inset 0 -1px 0 rgba(255,255,255,.06),0 24px 60px var(--shadow);
        backdrop-filter:var(--blur);
        -webkit-backdrop-filter:var(--blur);
    }}
    .hero:before {{
        content:"";
        position:absolute;
        inset:0;
        background:linear-gradient(115deg,rgba(255,255,255,.30) 0%,rgba(255,255,255,0) 38%);
        pointer-events:none;
    }}
    .hero:after {{
        content:"";
        position:absolute;
        width:280px; height:280px;
        right:-80px; top:-120px;
        border-radius:50%;
        background:radial-gradient(circle,rgba(110,170,255,.35),transparent 70%);
        pointer-events:none;
    }}
    .hero-top {{ display:flex; align-items:center; gap:10px; margin-bottom:12px; position:relative; z-index:1; }}
    .hero-kicker {{
        color:var(--accent);
        text-transform:uppercase;
        letter-spacing:2px;
        font-size:11px;
        font-weight:700;
    }}
    .hero h1 {{
        position:relative; z-index:1;
        font-size:clamp(28px,4vw,42px);
        line-height:1.15;
        margin:0 0 9px 0;
        font-weight:700;
    }}
    .hero p {{
        position:relative; z-index:1;
        margin:0;
        font-size:14px;
        max-width:760px;
        color:var(--muted);
    }}

    .section-heading {{ display:flex; align-items:center; gap:11px; margin:27px 0 16px; }}
    .section-dot {{
        width:9px; height:9px;
        border-radius:50%;
        background:var(--accent);
        box-shadow:0 0 15px var(--accent);
        flex-shrink:0;
    }}
    .section-heading h3 {{ margin:0; font-size:19px; font-weight:700; }}

    /* Glass cards */
    .glass-card {{
        position:relative;
        overflow:hidden;
        height:100%;
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:24px;
        padding:22px;
        margin-bottom:16px;
        box-shadow:inset 0 1px 0 var(--edge),inset 0 -1px 0 rgba(255,255,255,.05),0 16px 40px var(--shadow);
        backdrop-filter:var(--blur);
        -webkit-backdrop-filter:var(--blur);
        transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;
    }}
    .glass-card:before {{
        content:"";
        position:absolute;
        inset:0;
        background:linear-gradient(120deg,rgba(255,255,255,.22),rgba(255,255,255,0) 42%);
        pointer-events:none;
    }}
    .glass-card:hover {{
        transform:translateY(-4px);
        border-color:rgba(110,170,255,.55);
        box-shadow:inset 0 1px 0 var(--edge),0 22px 50px var(--shadow);
    }}
    .glass-card h3 {{ position:relative; font-size:17px; margin:0 0 9px 0; }}
    .glass-card p {{ position:relative; font-size:13px; line-height:1.65; margin:0; }}

    .feature-icon {{
        position:relative;
        width:44px; height:44px;
        display:flex; align-items:center; justify-content:center;
        border-radius:14px;
        background:var(--soft);
        border:1px solid var(--border);
        box-shadow:inset 0 1px 0 var(--edge);
        color:var(--primary);
        margin-bottom:15px;
    }}

    .lr-card {{ border-top:3px solid var(--primary); }}
    .rf-card {{ border-top:3px solid var(--secondary); }}
    .model-dot {{
        display:inline-block; width:10px; height:10px; border-radius:50%;
        margin-right:9px; vertical-align:middle;
    }}

    .result-value {{
        position:relative;
        font-family:'Inter',-apple-system,'Segoe UI',sans-serif;
        font-size:clamp(30px,4vw,39px);
        font-weight:700;
        color:var(--text);
        margin:13px 0 3px;
    }}
    .result-label {{
        position:relative;
        color:var(--muted);
        font-size:12px;
        text-transform:uppercase;
        letter-spacing:1px;
        font-weight:700;
    }}
    .status {{
        position:relative;
        background:var(--soft);
        border:1px solid var(--border);
        box-shadow:inset 0 1px 0 var(--edge);
        color:var(--accent);
        border-radius:14px;
        padding:11px 13px;
        text-align:center;
        font-weight:700;
        font-size:13px;
        margin-top:15px;
    }}

    /* Forms and controls */
    [data-testid="stForm"] {{
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:26px;
        padding:23px;
        box-shadow:inset 0 1px 0 var(--edge),0 16px 40px var(--shadow);
        backdrop-filter:var(--blur);
        -webkit-backdrop-filter:var(--blur);
    }}

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {{
        background:{c["input"]} !important;
        border:1px solid var(--border) !important;
        border-radius:12px !important;
        backdrop-filter:blur(12px);
        box-shadow:inset 0 1px 0 var(--edge);
    }}
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] div,
    [data-testid="stNumberInput"] button {{ color:var(--text) !important; }}

    div.stButton > button,
    div.stFormSubmitButton > button {{
        background:linear-gradient(135deg,var(--primary),var(--secondary));
        color:#fff !important;
        border:1px solid rgba(255,255,255,.35);
        border-radius:14px;
        min-height:46px;
        font-weight:700;
        box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 10px 26px var(--shadow);
        transition:all .25s ease;
    }}
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {{
        transform:translateY(-2px);
        filter:brightness(1.1);
        box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 14px 30px var(--shadow);
    }}

    [data-testid="stMetric"] {{
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:20px;
        padding:17px;
        box-shadow:inset 0 1px 0 var(--edge),0 12px 30px var(--shadow);
        backdrop-filter:var(--blur);
        -webkit-backdrop-filter:var(--blur);
    }}
    [data-testid="stMetricValue"] {{ color:var(--primary) !important; }}
    [data-testid="stMetricLabel"] {{ color:var(--muted) !important; }}

    [data-testid="stAlert"] {{
        background:var(--glass);
        border:1px solid var(--border);
        border-radius:18px;
        box-shadow:inset 0 1px 0 var(--edge);
        backdrop-filter:var(--blur);
        -webkit-backdrop-filter:var(--blur);
    }}
    [data-testid="stAlert"] p {{ color:var(--text) !important; }}

    [data-testid="stTabs"] button {{ color:var(--muted) !important; font-weight:700; }}
    [data-testid="stTabs"] button[aria-selected="true"] {{ color:var(--primary) !important; }}

    [data-testid="stDataFrame"] {{
        border:1px solid var(--border);
        border-radius:18px;
        overflow:hidden;
        box-shadow:inset 0 1px 0 var(--edge);
    }}

    [data-testid="stImage"] img {{ border-radius:18px; border:1px solid var(--border); }}

    hr {{ border-color:var(--border); }}

    .mini-label {{
        position:relative;
        color:var(--muted);
        font-size:11px;
        font-weight:700;
        text-transform:uppercase;
        letter-spacing:1.4px;
    }}

    .footer {{
        text-align:center;
        color:var(--muted);
        padding:28px 0 5px;
        font-size:12px;
        line-height:1.8;
    }}
    .footer-brand {{ display:inline-flex; align-items:center; gap:8px; color:var(--text); font-weight:700; margin-bottom:4px; }}

    @media (max-width: 700px) {{
        .block-container {{ padding-top:1rem; }}
        .hero {{ padding:23px 20px; border-radius:22px; }}
        .glass-card {{ padding:18px; }}
    }}
    </style>
    """, unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown(
        f"""<div class="brand">{logo_html(44)}<div><div class="brand-name">HeartGuard</div><div class="brand-sub">AI Health Intelligence</div></div></div>""",
        unsafe_allow_html=True
    )

    st.divider()
    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Patient Prediction",
            "SHAP Analysis",
            "Model Performance",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("**APPEARANCE**")

    theme = st.radio(
        "Choose theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        horizontal=True,
        label_visibility="collapsed",
        key="theme_selector"
    )

    if theme != st.session_state.theme:
        st.session_state.theme = theme
        st.rerun()

    st.divider()
    st.caption("RESEARCH PROTOTYPE")
    st.caption("UCI Cleveland Heart Disease Dataset")

# Apply theme after reading the selected theme so it styles the full app.
apply_theme(st.session_state.theme)

if not models_loaded:
    st.error(f"Model loading error: {model_error}")


# =========================================================
# REUSABLE UI
# =========================================================

def show_hero(title, subtitle, kicker="HEARTGUARD AI  /  RESEARCH WORKSPACE"):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-top">{logo_html(26)}<div class="hero-kicker">{kicker}</div></div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def show_section(title):
    st.markdown(f"""
    <div class="section-heading">
        <span class="section-dot"></span>
        <h3>{title}</h3>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":
    show_hero(
        "Understand Heart Health with AI",
        "An explainable machine learning workspace for exploring heart disease classification.",
        "AI HEALTH INTELLIGENCE  /  OVERVIEW"
    )

    show_section("Welcome to your research dashboard")

    st.markdown("""
    Explore patient features, compare two machine learning models,
    generate research predictions and understand model behaviour through SHAP.
    """)

    show_section("Platform overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="glass-card">
            <div class="feature-icon">{ICONS["models"]}</div>
            <h3>Two ML Models</h3>
            <p>Compare Logistic Regression and Random Forest classification outputs.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="glass-card">
            <div class="feature-icon">{ICONS["explain"]}</div>
            <h3>Explainable AI</h3>
            <p>Explore SHAP feature importance and summary visualisations.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="glass-card">
            <div class="feature-icon">{ICONS["dataset"]}</div>
            <h3>UCI Cleveland</h3>
            <p>Research built around the Cleveland heart disease dataset.</p>
        </div>
        """, unsafe_allow_html=True)

    show_section("Model snapshot")
    metric1, metric2, metric3 = st.columns(3)
    with metric1:
        st.metric("Logistic Regression Accuracy", "88.52%")
    with metric2:
        st.metric("Random Forest Accuracy", "88.52%")
    with metric3:
        st.metric("LR ROC-AUC", "96.65%")

    st.info(
        "Research disclaimer: HeartGuard AI is an educational prototype. "
        "Its outputs are not a diagnosis, medical advice or a clinically validated risk estimate."
    )


# =========================================================
# PATIENT PREDICTION
# =========================================================

elif page == "Patient Prediction":
    show_hero(
        "Patient Health Analysis",
        "Enter the dataset features below to generate outputs from both trained models.",
        "PREDICTION LAB  /  PATIENT INPUT"
    )

    show_section("Patient information")

    if not models_loaded:
        st.error("Models could not be loaded. Check the model and processed-data files.")
    else:
        with st.form("patient_form"):
            st.markdown('<div class="mini-label">PERSONAL & CLINICAL FEATURES</div>',
                        unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input("Age", 1, 100, 45)
                sex = st.selectbox(
                    "Sex", [0, 1],
                    format_func=lambda x: "Female" if x == 0 else "Male"
                )
                cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
                trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)

            with col2:
                chol = st.number_input("Cholesterol", 100, 600, 200)
                fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
                restecg = st.selectbox("Resting ECG", [0, 1, 2])
                thalach = st.number_input("Maximum Heart Rate", 60, 220, 150)

            with col3:
                exang = st.selectbox("Exercise Induced Angina", [0, 1])
                oldpeak = st.number_input("Oldpeak", 0.0, 7.0, 1.0, step=0.1)
                slope = st.selectbox("Slope", [0, 1, 2])
                ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
                thal = st.selectbox("Thal", [3, 6, 7])

            submitted = st.form_submit_button(
                "Analyse Patient",
                use_container_width=True
            )

        if submitted:
            patient_data = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal
            }])

            try:
                processed_data = preprocessor.transform(patient_data)
                lr_prediction = int(lr_model.predict(processed_data)[0])
                rf_prediction = int(rf_model.predict(processed_data)[0])
                lr_probability = float(lr_model.predict_proba(processed_data)[0][1]) * 100
                rf_probability = float(rf_model.predict_proba(processed_data)[0][1]) * 100

                st.session_state.prediction_results = {
                    "lr_prediction": lr_prediction,
                    "rf_prediction": rf_prediction,
                    "lr_probability": lr_probability,
                    "rf_probability": rf_probability
                }
            except Exception as e:
                st.error(f"Prediction error: {e}")

        results = st.session_state.prediction_results

        if results:
            show_section("Prediction results")
            col1, col2 = st.columns(2)

            with col1:
                lr_status = "Disease Present" if results["lr_prediction"] == 1 else "Disease Not Detected"
                st.markdown(f"""
                <div class="glass-card lr-card">
                    <div class="mini-label">MODEL 01</div>
                    <h3><span class="model-dot" style="background:var(--primary);box-shadow:0 0 12px var(--primary);"></span>Logistic Regression</h3>
                    <div class="result-value">{results["lr_probability"]:.2f}%</div>
                    <div class="result-label">Positive-class model probability</div>
                    <div class="status">{lr_status}</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                rf_status = "Disease Present" if results["rf_prediction"] == 1 else "Disease Not Detected"
                st.markdown(f"""
                <div class="glass-card rf-card">
                    <div class="mini-label">MODEL 02</div>
                    <h3><span class="model-dot" style="background:var(--secondary);box-shadow:0 0 12px var(--secondary);"></span>Random Forest</h3>
                    <div class="result-value">{results["rf_probability"]:.2f}%</div>
                    <div class="result-label">Positive-class model probability</div>
                    <div class="status">{rf_status}</div>
                </div>
                """, unsafe_allow_html=True)

            st.warning(
                "These are model outputs, not clinically calibrated personal risk estimates. "
                "A 'Disease Not Detected' result does not rule out heart disease. "
                "This application cannot diagnose or guide treatment."
            )


# =========================================================
# SHAP ANALYSIS
# =========================================================

elif page == "SHAP Analysis":
    show_hero(
        "Explainable Artificial Intelligence",
        "Explore which input features influenced model behaviour across the research dataset.",
        "MODEL INTERPRETABILITY  /  SHAP"
    )

    show_section("Feature importance visualisations")

    tab1, tab2 = st.tabs(["Logistic Regression", "Random Forest"])

    with tab1:
        st.markdown("#### Logistic Regression SHAP")
        col1, col2 = st.columns(2)

        with col1:
            path = BASE_DIR / "reports/figures/logistic_regression_shap_bar.png"
            if path.exists():
                st.image(str(path), caption="SHAP feature importance", use_container_width=True)
            else:
                st.warning("Logistic Regression SHAP bar plot not found.")

        with col2:
            path = BASE_DIR / "reports/figures/logistic_regression_shap_summary.png"
            if path.exists():
                st.image(str(path), caption="SHAP summary plot", use_container_width=True)
            else:
                st.warning("Logistic Regression SHAP summary plot not found.")

    with tab2:
        st.markdown("#### Random Forest SHAP")
        col1, col2 = st.columns(2)

        with col1:
            path = BASE_DIR / "reports/figures/random_forest_shap_bar.png"
            if path.exists():
                st.image(str(path), caption="SHAP feature importance", use_container_width=True)
            else:
                st.warning("Random Forest SHAP bar plot not found.")

        with col2:
            path = BASE_DIR / "reports/figures/random_forest_shap_summary.png"
            if path.exists():
                st.image(str(path), caption="SHAP summary plot", use_container_width=True)
            else:
                st.warning("Random Forest SHAP summary plot not found.")

    st.info(
        "SHAP describes model behaviour on the analysed dataset. "
        "Feature importance does not prove medical causation."
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":
    show_hero(
        "Model Performance",
        "Review the evaluation metrics and comparison plots from the UCI Cleveland test set.",
        "MODEL EVALUATION  /  PERFORMANCE"
    )

    show_section("Test set performance")

    performance = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        "Logistic Regression": ["88.52%", "83.87%", "92.86%", "88.14%", "96.65%"],
        "Random Forest": ["88.52%", "81.82%", "96.43%", "88.52%", "94.64%"]
    })

    st.dataframe(performance, use_container_width=True, hide_index=True)

    show_section("Cross-validation results")
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Logistic Regression CV ROC-AUC", "0.9021 ± 0.0142")
    with col2:
        st.metric("Random Forest CV ROC-AUC", "0.8987 ± 0.0282")

    show_section("Performance visualisations")
    col1, col2 = st.columns(2)

    with col1:
        path = BASE_DIR / "reports/uci_model_performance_comparison.png"
        if path.exists():
            st.image(str(path), caption="Model performance comparison", use_container_width=True)
        else:
            st.warning("Model performance comparison graph not found.")

    with col2:
        path = BASE_DIR / "reports/uci_roc_curve_comparison.png"
        if path.exists():
            st.image(str(path), caption="ROC curve comparison", use_container_width=True)
        else:
            st.warning("ROC curve comparison graph not found.")

    path = BASE_DIR / "reports/uci_confusion_matrix_comparison.png"
    if path.exists():
        st.image(str(path), caption="Confusion matrix comparison", use_container_width=True)
    else:
        st.warning("Confusion matrix comparison graph not found.")

    st.warning(
        "The test set contains only 61 samples. These results are preliminary "
        "and do not represent external clinical validation."
    )


# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":
    show_hero(
        "About HeartGuard AI",
        "A student research project exploring heart disease classification and explainable machine learning.",
        "PROJECT PROFILE  /  ABOUT"
    )

    show_section("Project information")

    st.markdown("""
    **HeartGuard AI** is an educational research application developed to explore
    machine learning approaches for heart disease classification.

    - **Dataset:** UCI Heart Disease Dataset (Cleveland)
    - **Machine learning models:** Logistic Regression and Random Forest Classifier
    - **Explainability:** SHAP feature importance and summary plots
    - **Technology stack:** Python, Streamlit, Scikit-learn, Pandas, SHAP and Matplotlib
    """)

    show_section("Research limitations")

    st.info("""
    1. This project uses a relatively small research dataset.
    2. Test performance is not external clinical validation.
    3. Model probabilities are not clinically calibrated.
    4. Predictions must not be used for diagnosis or medical decisions.
    5. Consult a qualified healthcare professional for medical concerns.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown(f"""<div class="footer"><div class="footer-brand">{logo_html(22)}HeartGuard AI</div><br>Explainable Machine Learning Research Project<br>Educational Prototype • Not a Medical Diagnostic Tool</div>""", unsafe_allow_html=True)
