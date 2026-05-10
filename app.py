import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import warnings
import time
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TruthLens · Fake News Detector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base:       #f0f7ff;
    --bg-card:       #ffffff;
    --bg-dark:       #1e3a5f;
    --bg-dark2:      #162d4a;
    --accent-blue:   #2563eb;
    --accent-sky:    #0ea5e9;
    --accent-green:  #10b981;
    --accent-red:    #ef4444;
    --accent-amber:  #f59e0b;
    --text-primary:  #0f172a;
    --text-secondary:#1e293b;
    --text-muted:    #475569;
    --border:        #bfdbfe;
    --shadow:        0 1px 3px rgba(37,99,235,0.08), 0 4px 16px rgba(37,99,235,0.06);
    --shadow-lg:     0 4px 24px rgba(37,99,235,0.14);
}

*, *::before, *::after { box-sizing: border-box; }

/* ── Global background + font ────────────────────────────────────────────── */
html, body { background-color: var(--bg-base) !important; }

.stApp {
    background-color: var(--bg-base) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* ── Force ALL text dark in main area ────────────────────────────────────── */
.stApp p,
.stApp span:not([data-testid="stSidebar"] span),
.stApp div,
.stApp label,
.stApp li,
.stApp small,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] em,
[data-testid="stMarkdownContainer"] a,
.stMarkdown p,
.stMarkdown span,
.stMarkdown li {
    color: var(--text-secondary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* ── Headings ────────────────────────────────────────────────────────────── */
h1, h2, h3, h4, h5,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}
h1 { font-weight: 800 !important; letter-spacing: -1.5px !important; }
h2 { letter-spacing: -0.8px !important; }

/* ── Main container ──────────────────────────────────────────────────────── */
.main .block-container {
    background-color: var(--bg-base) !important;
    padding-top: 28px !important;
    max-width: 1200px !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--bg-dark) 0%, var(--bg-dark2) 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li {
    color: rgba(255,255,255,0.82) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-weight: 800 !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.1) !important;
}

/* ── Radio buttons in sidebar ────────────────────────────────────────────── */
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stRadio p {
    color: rgba(255,255,255,0.78) !important;
    font-size: 13.5px !important;
}

/* ── Hero Banner ─────────────────────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, var(--bg-dark) 0%, #1d4ed8 60%, var(--accent-sky) 100%);
    border-radius: 20px;
    padding: 44px 52px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow-lg);
}
.hero-banner::before {
    content: '🔬';
    position: absolute;
    right: 52px;
    top: 50%;
    transform: translateY(-50%);
    font-size: 96px;
    opacity: 0.07;
    pointer-events: none;
}
.hero-banner::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at 80% 50%, rgba(14,165,233,0.18) 0%, transparent 60%);
    pointer-events: none;
}
.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 11px;
    color: rgba(255,255,255,0.8) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 14px;
    font-family: 'JetBrains Mono', monospace;
}
.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 40px;
    letter-spacing: -2px;
    line-height: 1.1;
    color: #ffffff !important;
    margin: 0 0 12px 0;
}
.hero-title em {
    font-style: italic;
    color: #93c5fd !important;
}
.hero-sub {
    font-size: 14px;
    color: rgba(255,255,255,0.62) !important;
    line-height: 1.7;
    max-width: 520px;
}

/* ── Cards ───────────────────────────────────────────────────────────────── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
}
.card-blue {
    background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 16px;
}

/* ── Verdict boxes ───────────────────────────────────────────────────────── */
.verdict-real {
    background: linear-gradient(135deg, #059669 0%, #10b981 100%);
    color: white;
    border-radius: 20px;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(16,185,129,0.3);
}
.verdict-fake {
    background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
    color: white;
    border-radius: 20px;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(239,68,68,0.3);
}
.verdict-uncertain {
    background: linear-gradient(135deg, #475569 0%, #64748b 100%);
    color: white;
    border-radius: 20px;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(71,85,105,0.25);
}
.verdict-icon { font-size: 60px; display: block; margin-bottom: 8px; }
.verdict-label {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #ffffff !important;
    margin: 6px 0;
}
.verdict-conf {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: rgba(255,255,255,0.8) !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.verdict-msg {
    margin-top: 18px;
    font-size: 13.5px;
    color: rgba(255,255,255,0.88) !important;
    line-height: 1.65;
}
.verdict-rec {
    font-size: 12px;
    color: rgba(255,255,255,0.7) !important;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid rgba(255,255,255,0.2);
}

/* ── Metric chips ────────────────────────────────────────────────────────── */
.metric-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #ffffff;
    border: 1.5px solid var(--border);
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 12px;
    font-family: 'JetBrains Mono', monospace;
    color: #1e293b !important;
    -webkit-text-fill-color: #1e293b !important;
    margin: 3px 4px;
    box-shadow: 0 1px 4px rgba(37,99,235,0.06);
}

/* ── Textarea ─────────────────────────────────────────────────────────────── */
.stTextArea textarea,
textarea {
    font-family: 'JetBrains Mono', monospace !important;
    background: #ffffff !important;
    color: #0f172a !important;
    border: 2px solid var(--border) !important;
    border-radius: 12px !important;
    font-size: 13.5px !important;
    line-height: 1.75 !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    caret-color: var(--accent-blue) !important;
    -webkit-text-fill-color: #0f172a !important;
}
.stTextArea textarea:focus,
textarea:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 4px rgba(37,99,235,0.10) !important;
    outline: none !important;
}
.stTextArea textarea::placeholder,
textarea::placeholder {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
}
/* Textarea label */
.stTextArea label,
.stTextArea [data-testid="stWidgetLabel"],
.stTextArea [data-testid="stWidgetLabel"] p {
    color: #0f172a !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    -webkit-text-fill-color: #0f172a !important;
}
/* All widget labels in main area */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stTextInput label,
.stSelectbox label {
    color: #0f172a !important;
    font-weight: 600 !important;
    -webkit-text-fill-color: #0f172a !important;
}
/* Input fields */
.stTextInput input {
    background: #ffffff !important;
    color: #0f172a !important;
    border: 2px solid var(--border) !important;
    border-radius: 10px !important;
    -webkit-text-fill-color: #0f172a !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 13.5px !important;
    letter-spacing: 0.01em !important;
    background: linear-gradient(135deg, var(--bg-dark) 0%, var(--accent-blue) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 11px 28px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.25) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(37,99,235,0.35) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border-radius: 12px !important;
    padding: 5px !important;
    gap: 3px !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow) !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    color: var(--text-muted) !important;
    padding: 8px 18px !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--bg-dark) 0%, var(--accent-blue) 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.3) !important;
}

/* ── Section divider ─────────────────────────────────────────────────────── */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 28px 0;
}

/* ── Stat boxes ──────────────────────────────────────────────────────────── */
.stat-row {
    display: flex;
    gap: 14px;
    margin-top: 20px;
}
.stat-box {
    flex: 1;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 16px;
    text-align: center;
    box-shadow: var(--shadow);
}
.stat-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1px;
    color: var(--accent-blue) !important;
}
.stat-lbl {
    font-size: 11px;
    color: var(--text-muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Tip / info boxes ────────────────────────────────────────────────────── */
.tip-box {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid var(--accent-amber);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 12.5px;
    margin: 12px 0;
    color: #78350f !important;
    -webkit-text-fill-color: #78350f !important;
    line-height: 1.65;
}
.tip-box * { color: #78350f !important; -webkit-text-fill-color: #78350f !important; }
.info-box {
    background: #eff6ff;
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent-blue);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 12.5px;
    margin: 12px 0;
    color: #1e40af !important;
    -webkit-text-fill-color: #1e40af !important;
    line-height: 1.65;
}
.info-box * { color: #1e40af !important; -webkit-text-fill-color: #1e40af !important; }

/* ── Signal bars ─────────────────────────────────────────────────────────── */
.signal-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 7px 0;
}
.signal-label {
    width: 128px;
    font-size: 11.5px;
    color: #475569 !important;
    -webkit-text-fill-color: #475569 !important;
    font-family: 'JetBrains Mono', monospace;
}
.signal-track {
    flex: 1;
    background: #dbeafe;
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
}
.signal-count {
    width: 22px;
    font-size: 11.5px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    text-align: right;
}

/* ── Example buttons ─────────────────────────────────────────────────────── */
.ex-btn-real {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #dcfce7;
    border: 1.5px solid #86efac;
    border-radius: 10px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 600;
    color: #166534 !important;
    cursor: pointer;
    transition: all 0.15s;
}
.ex-btn-fake {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #fee2e2;
    border: 1.5px solid #fca5a5;
    border-radius: 10px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 600;
    color: #991b1b !important;
    cursor: pointer;
    transition: all 0.15s;
}

/* ── Footer ──────────────────────────────────────────────────────────────── */
.footer {
    margin-top: 52px;
    padding: 24px 0;
    border-top: 1px solid var(--border);
    text-align: center;
    font-size: 12px;
    color: #475569 !important;
    -webkit-text-fill-color: #475569 !important;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.03em;
}
.footer * { color: #475569 !important; -webkit-text-fill-color: #475569 !important; }

/* ── Metric cards ─────────────────────────────────────────────────────────── */
.metric-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 20px;
    text-align: center;
    box-shadow: var(--shadow);
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
}
.metric-lbl {
    font-size: 11px;
    color: #475569 !important;
    -webkit-text-fill-color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 5px;
    font-family: 'JetBrains Mono', monospace;
}
.stat-num { color: #2563eb !important; -webkit-text-fill-color: #2563eb !important; }
.stat-lbl { color: #475569 !important; -webkit-text-fill-color: #475569 !important; }

/* ── Scrollbar ───────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #93c5fd; }

/* ── Code blocks ─────────────────────────────────────────────────────────── */
code, pre,
[data-testid="stCode"] * {
    font-family: 'JetBrains Mono', monospace !important;
    background: #f0f9ff !important;
    color: #0369a1 !important;
    -webkit-text-fill-color: #0369a1 !important;
    border: 1px solid #bae6fd !important;
    border-radius: 8px !important;
}

/* ── Selectbox ───────────────────────────────────────────────────────────── */
.stSelectbox > div > div {
    background: white !important;
    border-color: var(--border) !important;
    color: #0f172a !important;
}

/* ── Expander ────────────────────────────────────────────────────────────── */
.streamlit-expanderHeader,
[data-testid="stExpander"] > div:first-child {
    background: white !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: #0f172a !important;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] span {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
}

/* ── Streamlit native alerts ─────────────────────────────────────────────── */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div {
    color: #7c2d12 !important;
    -webkit-text-fill-color: #7c2d12 !important;
}

/* ── Card inner text ─────────────────────────────────────────────────────── */
.card p, .card span, .card li, .card strong {
    color: #1e293b !important;
    -webkit-text-fill-color: #1e293b !important;
}
.card h3 {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
}

/* sidebar logo */
.sidebar-logo {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: white !important;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sidebar-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    background: rgba(37,99,235,0.4);
    border: 1px solid rgba(147,197,253,0.4);
    border-radius: 6px;
    padding: 2px 7px;
    color: rgba(255,255,255,0.75) !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
</style>
""", unsafe_allow_html=True)


# ─── NLTK Setup ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def download_nltk():
    for pkg in ['stopwords', 'punkt', 'wordnet', 'punkt_tab']:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    return True

download_nltk()


# ─── Dataset ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_dataset():
    real = [
        "NASA successfully launched the James Webb Space Telescope from French Guiana. The telescope will study distant galaxies and exoplanets.",
        "The Federal Reserve announced a 0.25% interest rate increase to combat inflation. This is the seventh rate hike this year.",
        "Scientists at MIT developed a new battery technology that charges in under 5 minutes. The research was published in Nature.",
        "United Nations Climate Change Conference concluded with agreement on loss and damage fund. 200 nations participated.",
        "Microsoft announced acquisition of Activision Blizzard for $68.7 billion. The deal is subject to regulatory approval.",
        "Researchers discovered a new species of orchid in the Amazon rainforest. The plant has unique purple flowers.",
        "The World Health Organization reported decline in COVID-19 cases globally. Vaccination efforts continue.",
        "Tesla delivered record 1.3 million vehicles in 2022. Production increased at new factories.",
        "Harvard University study found that meditation reduces stress and anxiety. Research involved 1000 participants.",
        "European Union passed Digital Markets Act to regulate big tech companies. The law takes effect in spring 2024.",
        "Apple introduced new privacy features at WWDC. Users can now control tracking across all apps.",
        "The Olympic Committee announced Paris 2024 schedule. Six new sports will be added to the program.",
        "Bloomberg reported that renewable energy surpassed coal in US electricity generation for first time.",
        "FDA approved new Alzheimer's treatment drug. Clinical trials showed 35% reduction in cognitive decline.",
        "Japan's space agency successfully landed probe on asteroid Ryugu. Samples will return to Earth.",
        "Google announced new AI features for search. The update includes better natural language understanding.",
        "Netflix added 5 million new subscribers in Q3 2024. The streaming giant exceeded analyst expectations.",
        "Amazon opened its first cashier-less grocery store in London. The store uses computer vision technology.",
        "Spotify launched AI-powered playlist generator. The feature creates personalized music recommendations.",
        "Meta announced new virtual reality headset. The device features improved graphics and lighter design.",
        "Microsoft released Windows 12 beta version. Users report faster performance and new security features.",
        "Samsung unveiled foldable smartphone with improved durability. The device features water resistance.",
        "Intel announced new chip manufacturing plant in Ohio. The facility will create 3000 jobs.",
        "AMD released new graphics cards for gaming. The GPUs offer 40% better performance than previous generation.",
        "NVIDIA announced AI supercomputer for research institutions. The system can perform 1 exaflop of computing.",
        "University of Oxford developed COVID vaccine booster. The shot provides protection against new variants.",
        "Stanford researchers created artificial skin for robots. The material can sense temperature and pressure.",
        "MIT engineers built drone that can fly continuously for 5 days. The solar-powered aircraft set new record.",
        "Caltech scientists discovered new exoplanet 100 light years away. The planet may have liquid water.",
        "Berkeley researchers found plastic-eating bacteria. The discovery could help solve ocean pollution.",
        "Yale study links exercise to improved brain function. Regular physical activity boosts memory and learning.",
        "Princeton developed new solar cell efficiency record. The cells convert 40% of sunlight into electricity.",
        "Columbia University created artificial photosynthesis system producing clean fuel from sunlight.",
        "University of Chicago discovered new state of matter. The quantum material could enable faster computers.",
        "Penn State engineers built self-healing concrete. The material repairs cracks automatically using bacteria.",
        "Cornell researchers developed robot that can climb walls using electrostatic adhesion technology.",
        "Duke University created wireless pacemaker powered by radio waves from outside the body.",
        "Northwestern scientists invented skin-like display. The stretchable screen can be worn on clothing.",
        "Johns Hopkins developed blood test for cancer. The test detects 50 types of cancer with 90% accuracy.",
        "University of Washington created drone that cleans plastic from waterways.",
    ]
    fake = [
        "BREAKING: Government admits aliens exist and have been living among us for decades! Classified documents leaked!",
        "Miracle cure discovered! This one natural ingredient destroys cancer cells in 48 hours. Mainstream media hiding truth!",
        "Financial warning: Major banks will collapse next week! Withdraw all your money NOW before it's too late!",
        "SHOCKING: Vaccines contain microchips for government surveillance! Whistleblower reveals all!",
        "Celebrity death hoax: Famous actor found dead in mysterious circumstances. Family releases statement.",
        "Election fraud exposed! Thousands of fake ballots discovered in swing state. Officials covering up!",
        "Natural disaster prediction: Massive earthquake will hit California tomorrow. Experts terrified!",
        "Medical breakthrough that doctors don't want you to know: This $5 supplement reverses aging!",
        "Political scandal: President secretly negotiating with enemy nations. Impeachment imminent!",
        "Economic collapse: US dollar to become worthless next month. Convert to cryptocurrency now!",
        "Health warning: Common medication linked to sudden death. FDA covering up dangerous side effects!",
        "Secret society controls world governments. Leaked documents prove Illuminati existence!",
        "Celebrity exposed: Famous singer faked their death. Hidden camera footage reveals truth!",
        "Miracle weight loss: Lose 30 pounds in 2 weeks without exercise. Doctors are shocked!",
        "Government conspiracy: Chemtrails are spraying dangerous chemicals to control population!",
        "URGENT: New virus worse than COVID spreading rapidly. Media ordered not to report!",
        "Financial expert reveals secret to becoming millionaire in 30 days. Banks hate this trick!",
        "Ancient prophecy predicts end of world next month. Vatican confirms secret documents!",
        "Hollywood elite arrested for trafficking children. Mainstream news censoring story!",
        "Time travel confirmed: Man claims he traveled from 2050. Government trying to silence him!",
        "Moon landing hoax: Former astronaut admits footage was filmed in studio. Evidence leaked!",
        "Chemicals in tap water causing gender change in children. Study suppressed by EPA!",
        "5G towers causing coronavirus spread. Cell phone industry covering up connection!",
        "Bill Gates admits vaccines will reduce world population. Hidden camera footage exposed!",
        "Earth is actually flat according to new evidence. NASA caught editing satellite images!",
        "Obama arrested for treason. Breaking news that mainstream media won't report!",
        "Elite planning mass extinction event. Secret bunkers being built for billionaires only!",
        "New World Order to take over next week. UN preparing global government announcement!",
        "COVID vaccine alters your DNA. Whistleblower doctor loses medical license for telling truth!",
        "Trump wins Nobel Peace Prize. Committee tries to hide award due to political bias!",
        "Kylie Jenner pregnant with twins from alien encounter. Surrogate confirms story!",
        "Justin Bieber found dead in bathtub. Police investigating suspicious circumstances!",
        "Taylor Swift secretly married to Joe Biden. Wedding photos leaked on dark web!",
        "Elon Musk admits Tesla cars are autonomous alien technology. Government investigates!",
        "Jeff Bezos building space ark to escape dying Earth. Only billionaires invited!",
        "Zuckerberg is actually an alien robot. Facebook employees reveal shocking truth!",
        "Bitcoin to reach $1 million next week. Expert predicts complete dollar collapse!",
        "Real estate market crash imminent. Sell your house now before it's worthless!",
        "FDA admits common painkiller causes heart attacks. Class action lawsuit filed!",
        "Facebook to charge monthly fee starting tomorrow. Users must pay to keep accounts!",
    ]
    df = pd.DataFrame({
        'text': real + fake,
        'label': [1]*len(real) + [0]*len(fake)
    }).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ─── Preprocessor ─────────────────────────────────────────────────────────────
class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update({'said', 'would', 'could', 'also', 'one', 'two',
                                'three', 'may', 'see', 'get', 'make', 'time'})

    def preprocess(self, text):
        if not text or pd.isna(text):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\b\d+\b', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        try:
            words = word_tokenize(text)
            words = [self.lemmatizer.lemmatize(w) for w in words
                     if w not in self.stop_words and len(w) > 2]
            return ' '.join(words)
        except Exception:
            return text


# ─── Model Training ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_model():
    df = get_dataset()
    preprocessor = TextPreprocessor()
    df['cleaned'] = df['text'].apply(preprocessor.preprocess)

    X, y = df['cleaned'], df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=3000, ngram_range=(1, 2),
        min_df=2, max_df=0.9, sublinear_tf=True
    )
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42, C=1.5, class_weight='balanced')
    model.fit(X_tr, y_train)

    y_pred = model.predict(X_te)
    metrics = {
        'accuracy':  round(accuracy_score(y_test, y_pred) * 100, 1),
        'precision': round(precision_score(y_test, y_pred) * 100, 1),
        'recall':    round(recall_score(y_test, y_pred) * 100, 1),
        'f1':        round(f1_score(y_test, y_pred) * 100, 1),
        'cm':        confusion_matrix(y_test, y_pred).tolist(),
    }
    return model, vectorizer, preprocessor, df, metrics


# ─── Prediction ───────────────────────────────────────────────────────────────
def predict(text, model, vectorizer, preprocessor):
    cleaned = preprocessor.preprocess(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]
    fake_p, real_p = proba[0], proba[1]

    if real_p > 0.55:
        label, conf = "REAL", real_p
        verdict_class = "verdict-real"
        icon = "✅"
        msg = "This article shows characteristics of credible, factual reporting with measured language and proper sourcing."
        rec = "Content appears reliable. Cross-check with established news outlets for confirmation."
    elif fake_p > 0.55:
        label, conf = "FAKE", fake_p
        verdict_class = "verdict-fake"
        icon = "🚨"
        msg = "This article shows strong indicators of misinformation — sensational language, unverified claims, and fear triggers."
        rec = "Please verify from multiple trusted sources before sharing this content."
    else:
        label = "UNCERTAIN"
        conf = max(fake_p, real_p)
        verdict_class = "verdict-uncertain"
        icon = "⚠️"
        msg = "Mixed signals detected. The model is not confident in its classification."
        rec = "Manual fact-checking is strongly recommended for this content."

    return {
        'label': label, 'conf': conf, 'fake_p': fake_p, 'real_p': real_p,
        'verdict_class': verdict_class, 'icon': icon,
        'msg': msg, 'rec': rec, 'cleaned': cleaned,
    }


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        🔬 TruthLens
        <span class="sidebar-badge">v2.0</span>
    </div>
    <p style="font-size:11.5px;opacity:0.45;letter-spacing:.05em;text-transform:uppercase;
              margin-top:4px;font-family:'JetBrains Mono',monospace;">
        Fake News Detection System
    </p>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Navigation")
    page = st.radio(
        "", ["🔍  Analyze Article", "📊  Model Dashboard", "📚  About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### How It Works")
    st.markdown("""
<p style="font-size:12.5px;line-height:1.9;opacity:0.72;font-family:'Plus Jakarta Sans',sans-serif;">
① Text is cleaned &amp; lemmatized<br>
② TF-IDF converts words to vectors<br>
③ Logistic Regression classifies<br>
④ Probability scores show verdict
</p>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
<p style="font-size:10.5px;opacity:0.35;text-align:center;letter-spacing:.04em;
          font-family:'JetBrains Mono',monospace;">
Built with Streamlit · sklearn · NLTK
</p>
""", unsafe_allow_html=True)


# ─── Load model ───────────────────────────────────────────────────────────────
with st.spinner("Initializing TruthLens model…"):
    model, vectorizer, preprocessor, df, metrics = train_model()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Analyze
# ══════════════════════════════════════════════════════════════════════════════
if "Analyze" in page:

    # Hero
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">🔬 TruthLens · AI-Powered News Analysis</div>
        <h1 class="hero-title">Is it <em>Real</em> or Fake?</h1>
        <p class="hero-sub">
            Paste any news headline or article below. Our NLP model analyzes linguistic patterns,
            sensational language, and credibility signals to detect misinformation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Quick examples
    st.markdown('<p style="font-size:13px;font-weight:700;color:#0f172a !important;-webkit-text-fill-color:#0f172a;margin-bottom:10px;">Quick load examples →</p>', unsafe_allow_html=True)
    ecol1, ecol2, ecol3 = st.columns([1, 1, 2])
    with ecol1:
        if st.button("✅  Real News Sample", use_container_width=True):
            st.session_state['input_text'] = (
                "NASA's Perseverance rover has discovered evidence of ancient microbial life on Mars. "
                "The rover found organic molecules in rock samples from the Jezero crater, which scientists "
                "believe was once a lake. This discovery marks a significant step in understanding Mars' "
                "potential to support life, and the findings were published in the journal Science."
            )
    with ecol2:
        if st.button("🚨  Fake News Sample", use_container_width=True):
            st.session_state['input_text'] = (
                "BREAKING: Miracle cure DESTROYS cancer cells in 48 hours! "
                "Doctors are SHOCKED by this natural remedy that pharmaceutical companies DON'T want "
                "you to know about! Click here to buy NOW before supplies run out! Share before they "
                "DELETE this post!"
            )

    default_val = st.session_state.get('input_text', '')

    st.markdown("")
    news_text = st.text_area(
        "Paste your news article or headline below",
        value=default_val,
        height=190,
        placeholder="e.g. The Federal Reserve raised interest rates by 0.5% to combat rising inflation, according to an official statement…",
    )

    word_count = len(news_text.split()) if news_text.strip() else 0
    char_count = len(news_text)
    st.markdown(
        f'<span class="metric-chip">📝 {word_count} words</span>'
        f'<span class="metric-chip">🔤 {char_count} chars</span>',
        unsafe_allow_html=True
    )

    st.markdown("")
    run_col, _, clear_col = st.columns([2, 4, 1])
    with run_col:
        analyze_clicked = st.button("🔍  Analyze Article", use_container_width=True)
    with clear_col:
        if st.button("✕  Clear"):
            st.session_state['input_text'] = ''
            st.rerun()

    if analyze_clicked:
        if not news_text.strip():
            st.warning("Please enter some text to analyze.")
        elif word_count < 5:
            st.warning("Please enter at least a few words for a reliable analysis.")
        else:
            with st.spinner("Analyzing linguistic patterns…"):
                time.sleep(0.6)
                res = predict(news_text, model, vectorizer, preprocessor)

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

            # Verdict + Charts
            v_col, p_col = st.columns([1, 1], gap="large")

            with v_col:
                st.markdown(f"""
                <div class="{res['verdict_class']}">
                    <span class="verdict-icon">{res['icon']}</span>
                    <div class="verdict-label">{res['label']}</div>
                    <div class="verdict-conf">Confidence · {res['conf']*100:.1f}%</div>
                    <p class="verdict-msg">{res['msg']}</p>
                    <p class="verdict-rec">💡 {res['rec']}</p>
                </div>
                """, unsafe_allow_html=True)

            with p_col:
                # Probability bar chart
                fig = go.Figure(go.Bar(
                    x=[res['fake_p']*100, res['real_p']*100],
                    y=['Fake', 'Real'],
                    orientation='h',
                    marker=dict(
                        color=['#ef4444', '#10b981'],
                        line=dict(width=0),
                    ),
                    text=[f"{res['fake_p']*100:.1f}%", f"{res['real_p']*100:.1f}%"],
                    textposition='outside',
                    textfont=dict(family='JetBrains Mono', size=13, color='#0f172a'),
                ))
                fig.update_layout(
                    title=dict(text="Probability Breakdown", font=dict(family='Plus Jakarta Sans', size=15, color='#0f172a', weight=700)),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(255,255,255,0.6)',
                    xaxis=dict(range=[0, 115], showgrid=False, showticklabels=False, zeroline=False),
                    yaxis=dict(showgrid=False, tickfont=dict(family='JetBrains Mono', size=13, color='#334155')),
                    height=200,
                    margin=dict(l=0, r=70, t=40, b=0),
                    bargap=0.35,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Confidence gauge
                gauge_color = '#10b981' if res['label']=='REAL' else '#ef4444' if res['label']=='FAKE' else '#64748b'
                fig2 = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=res['conf']*100,
                    number=dict(suffix="%", font=dict(family='Plus Jakarta Sans', size=28, color='#0f172a')),
                    gauge=dict(
                        axis=dict(range=[0, 100], tickfont=dict(size=10, color='#94a3b8')),
                        bar=dict(color=gauge_color, thickness=0.7),
                        bgcolor='#dbeafe',
                        borderwidth=0,
                        steps=[
                            dict(range=[0, 50], color='#eff6ff'),
                            dict(range=[50, 75], color='#dbeafe'),
                            dict(range=[75, 100], color='#bfdbfe'),
                        ],
                    ),
                    title=dict(text="Confidence Score", font=dict(family='Plus Jakarta Sans', size=13, color='#64748b')),
                ))
                fig2.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    height=190,
                    margin=dict(l=10, r=10, t=30, b=0),
                )
                st.plotly_chart(fig2, use_container_width=True)

            # Linguistic Signals
            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
            st.markdown("#### 🧬 Linguistic Signal Analysis")

            FAKE_PATTERNS = {
                'ALL CAPS words':    r'\b[A-Z]{3,}\b',
                'Exclamations':      r'!',
                'Questions':         r'\?',
                'Sensational verbs': r'\b(BREAKING|SHOCKING|EXPOSED|LEAKED|REVEALED|URGENT|ALERT)\b',
                'Fear triggers':     r'\b(collapse|crash|destroy|danger|threat|crisis|catastrophe)\b',
                'Buy/Click calls':   r'\b(click|buy|share|download|subscribe)\b',
            }
            REAL_PATTERNS = {
                'Source citations':  r'\b(according to|reported|stated|said|announced|published)\b',
                'Stats/Percentages': r'\d+(\.\d+)?%',
                'Proper nouns':      r'\b[A-Z][a-z]+\b',
                'Institutions':      r'\b(University|Institute|Agency|Organization|Department)\b',
                'Research language': r'\b(study|research|evidence|data|findings)\b',
                'Time references':   r'\b(today|yesterday|this week|this year|2024|2025)\b',
            }

            sig_col1, sig_col2 = st.columns(2)

            with sig_col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<p style="font-weight:700;font-size:13.5px;color:#ef4444;-webkit-text-fill-color:#ef4444;margin-bottom:12px;">🚨 Fake-news Indicators</p>', unsafe_allow_html=True)
                for name, pattern in FAKE_PATTERNS.items():
                    hits = len(re.findall(pattern, news_text, re.IGNORECASE))
                    bar = min(hits * 20, 100)
                    bar_color = "#ef4444" if hits > 0 else "#dbeafe"
                    count_color = "#ef4444" if hits > 0 else "#94a3b8"
                    st.markdown(
                        f'<div class="signal-row">'
                        f'<div class="signal-label" style="color:#475569;-webkit-text-fill-color:#475569;">{name}</div>'
                        f'<div class="signal-track"><div style="width:{bar}%;background:{bar_color};height:100%;border-radius:6px;transition:width 0.5s;"></div></div>'
                        f'<div class="signal-count" style="color:{count_color};-webkit-text-fill-color:{count_color};">{hits}</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            with sig_col2:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<p style="font-weight:700;font-size:13.5px;color:#10b981;-webkit-text-fill-color:#10b981;margin-bottom:12px;">✅ Real-news Indicators</p>', unsafe_allow_html=True)
                for name, pattern in REAL_PATTERNS.items():
                    hits = len(re.findall(pattern, news_text, re.IGNORECASE))
                    bar = min(hits * 15, 100)
                    bar_color = "#10b981" if hits > 0 else "#dbeafe"
                    count_color = "#10b981" if hits > 0 else "#94a3b8"
                    st.markdown(
                        f'<div class="signal-row">'
                        f'<div class="signal-label" style="color:#475569;-webkit-text-fill-color:#475569;">{name}</div>'
                        f'<div class="signal-track"><div style="width:{bar}%;background:{bar_color};height:100%;border-radius:6px;transition:width 0.5s;"></div></div>'
                        f'<div class="signal-count" style="color:{count_color};-webkit-text-fill-color:{count_color};">{hits}</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            # Preprocessed text
            with st.expander("🔎 View preprocessed text"):
                st.code(res['cleaned'], language=None)

            st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="tip-box">
            ⚠️ <strong>Disclaimer:</strong> TruthLens uses ML pattern matching and should not be the sole basis
            for determining news authenticity. Always cross-reference with established fact-checking sources
            like Snopes, PolitiFact, or AP Fact Check.
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ══════════════════════════════════════════════════════════════════════════════
elif "Dashboard" in page:

    st.markdown("## 📊 Model Performance Dashboard")
    st.markdown('<p style="color:#475569;-webkit-text-fill-color:#475569;font-size:14px;margin-top:-8px;">Training metrics, feature importance, and dataset statistics</p>', unsafe_allow_html=True)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Metric cards
    m1, m2, m3, m4 = st.columns(4)
    for col, key, label, color in [
        (m1, 'accuracy',  'Accuracy',  '#2563eb'),
        (m2, 'precision', 'Precision', '#10b981'),
        (m3, 'recall',    'Recall',    '#f59e0b'),
        (m4, 'f1',        'F1-Score',  '#8b5cf6'),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="border-top:4px solid {color};">
                <div class="metric-val" style="color:{color};-webkit-text-fill-color:{color};">{metrics[key]}%</div>
                <div class="metric-lbl" style="color:#475569;-webkit-text-fill-color:#475569;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")
    tab1, tab2, tab3 = st.tabs(["  Confusion Matrix  ", "  Feature Importance  ", "  Dataset Stats  "])

    with tab1:
        cm = np.array(metrics['cm'])
        labels = ['Fake', 'Real']
        fig = go.Figure(go.Heatmap(
            z=cm[::-1],
            x=labels,
            y=labels[::-1],
            colorscale=[[0, '#eff6ff'], [0.5, '#3b82f6'], [1, '#1e3a5f']],
            showscale=False,
            text=cm[::-1],
            texttemplate='<b>%{text}</b>',
            textfont=dict(family='Plus Jakarta Sans', size=32, color='white'),
        ))
        fig.update_layout(
            title=dict(text="Confusion Matrix (Test Set)", font=dict(family='Plus Jakarta Sans', size=16, color='#0f172a', weight=700)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(title='Predicted', tickfont=dict(family='JetBrains Mono', size=13, color='#334155')),
            yaxis=dict(title='Actual', tickfont=dict(family='JetBrains Mono', size=13, color='#334155')),
            height=380,
            margin=dict(l=60, r=20, t=50, b=60),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        feature_names = vectorizer.get_feature_names_out()
        coefs = model.coef_[0]
        n = 15

        top_real = sorted(zip(coefs, feature_names), reverse=True)[:n]
        top_fake = sorted(zip(coefs, feature_names))[:n]

        fc1, fc2 = st.columns(2)
        with fc1:
            rf = pd.DataFrame({'Feature': [f for _, f in top_real], 'Score': [c for c, _ in top_real]})
            fig = px.bar(rf, x='Score', y='Feature', orientation='h',
                         color_discrete_sequence=['#10b981'], title='Top Real News Keywords')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(255,255,255,0.5)',
                font=dict(family='JetBrains Mono', size=12, color='#334155'),
                title_font=dict(family='Plus Jakarta Sans', size=15, weight=700),
                height=440, yaxis=dict(autorange='reversed'),
                margin=dict(l=0, r=20, t=44, b=20),
            )
            fig.update_xaxes(showgrid=True, gridcolor='#dbeafe', zeroline=False)
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, use_container_width=True)

        with fc2:
            ff = pd.DataFrame({'Feature': [f for _, f in top_fake], 'Score': [abs(c) for c, _ in top_fake]})
            fig = px.bar(ff, x='Score', y='Feature', orientation='h',
                         color_discrete_sequence=['#ef4444'], title='Top Fake News Keywords')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(255,255,255,0.5)',
                font=dict(family='JetBrains Mono', size=12, color='#334155'),
                title_font=dict(family='Plus Jakarta Sans', size=15, weight=700),
                height=440, yaxis=dict(autorange='reversed'),
                margin=dict(l=0, r=20, t=44, b=20),
            )
            fig.update_xaxes(showgrid=True, gridcolor='#dbeafe', zeroline=False)
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        dc1, dc2 = st.columns([1, 1])
        with dc1:
            dist = df['label'].value_counts().reset_index()
            dist.columns = ['Class', 'Count']
            dist['Class'] = dist['Class'].map({1: 'Real', 0: 'Fake'})
            fig = go.Figure(go.Pie(
                labels=dist['Class'], values=dist['Count'],
                hole=0.6,
                marker=dict(colors=['#10b981', '#ef4444'], line=dict(width=0)),
                textfont=dict(family='JetBrains Mono', size=13),
            ))
            fig.update_layout(
                title=dict(text="Class Distribution", font=dict(family='Plus Jakarta Sans', size=15, color='#0f172a', weight=700)),
                paper_bgcolor='rgba(0,0,0,0)',
                legend=dict(font=dict(family='JetBrains Mono', size=12), orientation='h'),
                height=300,
                margin=dict(l=0, r=0, t=44, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        with dc2:
            df['word_count'] = df['text'].apply(lambda x: len(x.split()))
            fig = go.Figure()
            for label, color, name in [(1, '#10b981', 'Real'), (0, '#ef4444', 'Fake')]:
                wcs = df[df['label']==label]['word_count']
                fig.add_trace(go.Box(
                    y=wcs, name=name,
                    marker=dict(color=color),
                    line=dict(color=color),
                    fillcolor=color + '22',
                ))
            fig.update_layout(
                title=dict(text="Word Count Distribution", font=dict(family='Plus Jakarta Sans', size=15, color='#0f172a', weight=700)),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(255,255,255,0.5)',
                yaxis=dict(gridcolor='#dbeafe', tickfont=dict(family='JetBrains Mono', size=11, color='#334155')),
                xaxis=dict(tickfont=dict(family='JetBrains Mono', size=12, color='#334155')),
                height=300,
                showlegend=False,
                margin=dict(l=0, r=0, t=44, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-box">
                <div class="stat-num" style="color:#2563eb;-webkit-text-fill-color:#2563eb;">{len(df)}</div>
                <div class="stat-lbl" style="color:#475569;-webkit-text-fill-color:#475569;">Total Samples</div>
            </div>
            <div class="stat-box">
                <div class="stat-num" style="color:#2563eb;-webkit-text-fill-color:#2563eb;">{len(df[df.label==1])}</div>
                <div class="stat-lbl" style="color:#475569;-webkit-text-fill-color:#475569;">Real News</div>
            </div>
            <div class="stat-box">
                <div class="stat-num" style="color:#2563eb;-webkit-text-fill-color:#2563eb;">{len(df[df.label==0])}</div>
                <div class="stat-lbl" style="color:#475569;-webkit-text-fill-color:#475569;">Fake News</div>
            </div>
            <div class="stat-box">
                <div class="stat-num" style="color:#2563eb;-webkit-text-fill-color:#2563eb;">3k</div>
                <div class="stat-lbl" style="color:#475569;-webkit-text-fill-color:#475569;">TF-IDF Features</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: About
# ══════════════════════════════════════════════════════════════════════════════
elif "About" in page:
    st.markdown("## 📚 About TruthLens")
    st.markdown('<p style="color:#475569;-webkit-text-fill-color:#475569;font-size:14px;margin-top:-8px;">Architecture, tech stack, and how to run locally</p>', unsafe_allow_html=True)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3 style="margin-top:0;color:#0f172a;-webkit-text-fill-color:#0f172a;">🔬 How the Model Works</h3>
    <p style="line-height:1.85;color:#1e293b;-webkit-text-fill-color:#1e293b;font-size:13.5px;">
    TruthLens uses a <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">Logistic Regression classifier</strong> trained on a balanced dataset of
    real and fake news articles. Text is preprocessed using NLTK — cleaned, stopwords removed,
    and lemmatized — then converted into numerical features using <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">TF-IDF vectorization</strong>
    with unigram + bigram features. The model assigns probability scores to each class and applies a
    confidence threshold of 0.55 for determinate predictions. Scores below this threshold are flagged as uncertain.
    </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
        <h3 style="margin-top:0;color:#0f172a;-webkit-text-fill-color:#0f172a;">🧩 Tech Stack</h3>
        <p style="font-size:13px;line-height:2.1;color:#1e293b;-webkit-text-fill-color:#1e293b;">
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">Streamlit</strong> — UI framework<br>
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">scikit-learn</strong> — ML pipeline<br>
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">NLTK</strong> — NLP preprocessing<br>
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">Plotly</strong> — Interactive charts<br>
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">Pandas / NumPy</strong> — Data handling<br>
        • <strong style="color:#0f172a;-webkit-text-fill-color:#0f172a;">WordCloud</strong> — Visualizations
        </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h3 style="margin-top:0;color:#0f172a;-webkit-text-fill-color:#0f172a;">📋 Pipeline Steps</h3>
        <p style="font-size:13px;line-height:2.1;color:#1e293b;-webkit-text-fill-color:#1e293b;">
        ① Lowercase conversion<br>
        ② URL &amp; email removal<br>
        ③ Punctuation stripping<br>
        ④ Stopword removal<br>
        ⑤ WordNet Lemmatization<br>
        ⑥ TF-IDF (1–2 ngrams, 3000 features)<br>
        ⑦ Logistic Regression predict
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    ℹ️ <strong style="color:#1e40af;-webkit-text-fill-color:#1e40af;">Important:</strong> This model is trained on a curated sample dataset for educational purposes.
    Real-world fake news detection requires larger, more diverse datasets and additional signals like metadata,
    source credibility, and image analysis. Always use multiple fact-checking methods.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3 style="margin-top:0;color:#0f172a;-webkit-text-fill-color:#0f172a;">🚀 Run Locally</h3>
    <pre style="background:#f0f9ff;border:1px solid #bae6fd;border-radius:10px;padding:18px;
                font-size:12.5px;overflow-x:auto;color:#0369a1;-webkit-text-fill-color:#0369a1;line-height:1.8;">
pip install streamlit scikit-learn nltk plotly wordcloud matplotlib pandas numpy

python -m nltk.downloader stopwords punkt wordnet punkt_tab

streamlit run fake_news_detector_app.py</pre>
    </div>
    """, unsafe_allow_html=True)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    TruthLens · Fake News Detection System · Built with Streamlit &amp; scikit-learn<br>
    <span style="color:#475569;-webkit-text-fill-color:#475569;opacity:.6;">For educational purposes only — always verify with trusted sources</span>
</div>
""", unsafe_allow_html=True)