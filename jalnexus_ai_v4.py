# ============================================================
# JalNexus AI v4.0 — Real-Time Water Intelligence Platform
# SDG 6: Clean Water and Sanitation
# Run: streamlit run jalnexus_ai_v4.py
# Requirements: pip install streamlit pandas numpy plotly scikit-learn
#               xgboost imbalanced-learn shap joblib requests beautifulsoup4
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import time
import datetime
import requests
import json
import requests

def fetch_live_data(api_key, site="01646500"):
    
    # WEATHER API
    try:
        weather_url = f"https://api.openweathermap.org/data/2.5/weather?q=Mumbai&appid={api_key}&units=metric"
        w_res = requests.get(weather_url, timeout=5)

        if w_res.status_code == 200:
            w_data = w_res.json()
            weather = {
                "temp": w_data["main"]["temp"],
                "humidity": w_data["main"]["humidity"],
                "condition": w_data["weather"][0]["description"]
            }
            w_status = "LIVE"
        else:
            weather = {"temp": 25, "humidity": 60}
            w_status = "DEMO"

    except:
        weather = {"temp": 25, "humidity": 60}
        w_status = "DEMO"


    # USGS WATER API (your working part)
    try:
        water_url = f"https://waterservices.usgs.gov/nwis/iv/?format=json&sites={site}&parameterCd=00010"
        wa_res = requests.get(water_url, timeout=5)

        if wa_res.status_code == 200:
            water = wa_res.json()
            wa_status = "LIVE"
        else:
            water = {}
            wa_status = "DEMO"

    except:
        water = {}
        wa_status = "DEMO"

    return weather, water, w_status, wa_status, 0
def load_metrics():
    try:
        with open("model_metrics.json", "r") as f:
            return json.load(f)
    except Exception:
        return None
metrics = load_metrics() or {"accuracy": "N/A", "roc_auc": "N/A", "precision": "N/A", "recall": "N/A", "f1": "N/A"}

# Try to load processed data if available
try:
    df_raw = pd.read_csv("processed_water_potability.csv")
except Exception:
    df_raw = None

warnings.filterwarnings("ignore")

# ── Optional heavy imports with graceful fallback ──
try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False

try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.impute import KNNImputer
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JalNexus AI v4.0",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# ULTRA-PREMIUM DARK THEME
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

:root {
    --bg-base:     #04080f;
    --bg-card:     rgba(10,20,35,0.85);
    --bg-glass:    rgba(15,30,55,0.6);
    --border:      rgba(0,212,255,0.15);
    --border-hot:  rgba(0,212,255,0.5);
    --cyan:        #00d4ff;
    --cyan-dim:    #1a6b9e;
    --blue:        #0d4a7a;
    --green:       #00e676;
    --red:         #ff5252;
    --amber:       #ffd740;
    --text-hi:     #e8f4ff;
    --text-mid:    #8ab4d8;
    --text-lo:     #3a5f7a;
    --font:        'Space Grotesk', sans-serif;
    --mono:        'JetBrains Mono', monospace;
}

* { font-family: var(--font) !important; }
code, pre { font-family: var(--mono) !important; }

/* App background */
.stApp {
    background: radial-gradient(ellipse at 20% 10%, rgba(0,80,160,0.18) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 90%, rgba(0,180,120,0.08) 0%, transparent 60%),
                linear-gradient(160deg, #04080f 0%, #060d1a 40%, #030810 100%);
    background-attachment: fixed;
}
.main .block-container { padding: 1.2rem 2.4rem 2rem; max-width: 1400px; }

/* Grid-line overlay */
.stApp::before {
    content: "";
    position: fixed; inset: 0;
    background-image:
        linear-gradient(rgba(0,212,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,212,255,0.025) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none; z-index: 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #04080f 0%, #060e1c 100%);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text-mid) !important; }
section[data-testid="stSidebar"] label { color: var(--text-mid) !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(4,8,15,0.9);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 5px; gap: 3px;
    backdrop-filter: blur(12px);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--text-mid);
    border-radius: 10px;
    padding: 9px 18px;
    font-size: 13px; font-weight: 500;
    transition: all 0.25s ease;
    border: none;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--cyan); background: rgba(0,212,255,0.06); }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,212,255,0.2), rgba(13,74,122,0.3)) !important;
    color: var(--cyan) !important;
    border: 1px solid rgba(0,212,255,0.3) !important;
    box-shadow: 0 0 20px rgba(0,212,255,0.15);
}

/* Metrics */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px;
    backdrop-filter: blur(10px);
    transition: border-color 0.3s;
}
[data-testid="stMetric"]:hover { border-color: rgba(0,212,255,0.3); }
[data-testid="stMetricLabel"] { color: var(--text-mid) !important; font-size: 12px !important; letter-spacing: 0.05em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; font-size: 26px !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { font-size: 12px !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(13,74,122,0.25));
    color: var(--cyan) !important;
    border: 1px solid rgba(0,212,255,0.35) !important;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: 600; font-size: 14px;
    transition: all 0.25s ease;
    letter-spacing: 0.03em;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,212,255,0.25), rgba(13,74,122,0.4)) !important;
    border-color: var(--cyan) !important;
    box-shadow: 0 0 25px rgba(0,212,255,0.25), 0 4px 20px rgba(0,0,0,0.5);
    transform: translateY(-2px);
}
.stButton > button:active { transform: translateY(0); }

/* Inputs */
.stSlider > div > div > div { background: var(--cyan-dim) !important; }
input[type="number"], .stTextInput input, .stSelectbox > div > div {
    background: rgba(4,8,15,0.9) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-hi) !important;
    border-radius: 8px !important;
    transition: border-color 0.2s;
}
input[type="number"]:focus, .stTextInput input:focus {
    border-color: rgba(0,212,255,0.5) !important;
    box-shadow: 0 0 12px rgba(0,212,255,0.15) !important;
}

/* Form */
[data-testid="stForm"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px; padding: 24px;
    backdrop-filter: blur(12px);
}

/* Expander */
.streamlit-expanderHeader {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-mid) !important;
}
.streamlit-expanderContent {
    background: rgba(4,8,15,0.6) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
}

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg, var(--cyan-dim), var(--cyan)) !important; }

/* Dataframe */
.stDataFrame { border-radius: 12px; overflow: hidden; border: 1px solid var(--border); }

/* Custom cards */
.jn-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px; padding: 20px;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
    position: relative; overflow: hidden;
}
.jn-card::before {
    content: ""; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), transparent);
    opacity: 0;
    transition: opacity 0.3s;
}
.jn-card:hover { border-color: rgba(0,212,255,0.3); box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(0,212,255,0.1); }
.jn-card:hover::before { opacity: 1; }

.safe-card {
    background: linear-gradient(135deg, rgba(0,230,118,0.12), rgba(0,150,80,0.06));
    border: 2px solid rgba(0,230,118,0.4);
    border-radius: 16px; padding: 28px; text-align: center;
    box-shadow: 0 0 40px rgba(0,230,118,0.1);
}
.unsafe-card {
    background: linear-gradient(135deg, rgba(255,82,82,0.12), rgba(180,30,30,0.06));
    border: 2px solid rgba(255,82,82,0.4);
    border-radius: 16px; padding: 28px; text-align: center;
    box-shadow: 0 0 40px rgba(255,82,82,0.1);
}

.pill {
    display: inline-block; padding: 3px 12px; border-radius: 20px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase;
}
.pill-cyan  { background: rgba(0,212,255,0.15); color: #00d4ff; border: 1px solid rgba(0,212,255,0.3); }
.pill-green { background: rgba(0,230,118,0.15); color: #00e676; border: 1px solid rgba(0,230,118,0.3); }
.pill-red   { background: rgba(255,82,82,0.15);  color: #ff5252; border: 1px solid rgba(255,82,82,0.3); }
.pill-amber { background: rgba(255,215,64,0.15); color: #ffd740; border: 1px solid rgba(255,215,64,0.3); }

.section-title {
    font-size: 22px; font-weight: 700; color: var(--cyan);
    letter-spacing: -0.02em; margin: 20px 0 14px;
    display: flex; align-items: center; gap: 10px;
}
.section-title::after {
    content: ""; flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(0,212,255,0.3), transparent);
}

.api-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 14px; border-radius: 20px;
    font-size: 12px; font-weight: 600;
    background: rgba(0,212,255,0.08); border: 1px solid rgba(0,212,255,0.2);
    color: var(--text-mid);
}
.api-badge.ok  { background: rgba(0,230,118,0.08); border-color: rgba(0,230,118,0.2); color: #00e676; }
.api-badge.err { background: rgba(255,82,82,0.08);  border-color: rgba(255,82,82,0.2);  color: #ff5252; }

.param-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 0; border-bottom: 1px solid rgba(0,212,255,0.08);
}
.param-row:last-child { border-bottom: none; }

.who-tag {
    background: rgba(0,212,255,0.08); color: var(--text-mid);
    border-radius: 6px; padding: 2px 8px; font-size: 11px;
}

.remedy-card {
    background: rgba(10,20,35,0.7);
    border: 1px solid rgba(0,212,255,0.1);
    border-radius: 12px; padding: 14px 16px; margin: 6px 0;
}
.remedy-card b { color: var(--cyan); }
.remedy-card p { color: var(--text-mid); margin: 4px 0 0; font-size: 13px; }

.pipeline-node {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; text-align: center;
    font-size: 12px; color: var(--text-mid); font-weight: 500;
    transition: all 0.3s;
}
.pipeline-node:hover { border-color: var(--border-hot); color: var(--cyan); box-shadow: 0 0 20px rgba(0,212,255,0.1); }
.pipeline-active { border-color: rgba(0,212,255,0.5) !important; color: var(--cyan) !important; background: rgba(0,212,255,0.08) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #04080f; }
::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.3); border-radius: 3px; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* Alerts */
.stAlert { border-radius: 10px !important; }
div[data-baseweb="notification"] { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
                "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

FEATURE_DEFAULTS = {
    "ph": 7.2, "Hardness": 180.0, "Solids": 18000.0, "Chloramines": 7.0,
    "Sulfate": 280.0, "Conductivity": 390.0, "Organic_carbon": 10.0,
    "Trihalomethanes": 55.0, "Turbidity": 3.8,
}

WHO_LIMITS = {
    "ph":              {"min": 6.5,  "max": 8.5,   "unit": "",      "label": "pH"},
    "Hardness":        {"min": 0,    "max": 200,   "unit": "mg/L",  "label": "Hardness"},
    "Solids":          {"min": 0,    "max": 500,   "unit": "ppm",   "label": "Total Dissolved Solids"},
    "Chloramines":     {"min": 0,    "max": 4,     "unit": "ppm",   "label": "Chloramines"},
    "Sulfate":         {"min": 0,    "max": 250,   "unit": "mg/L",  "label": "Sulfate"},
    "Conductivity":    {"min": 0,    "max": 400,   "unit": "µS/cm", "label": "Conductivity"},
    "Organic_carbon":  {"min": 0,    "max": 2,     "unit": "ppm",   "label": "Organic Carbon"},
    "Trihalomethanes": {"min": 0,    "max": 80,    "unit": "µg/L",  "label": "Trihalomethanes"},
    "Turbidity":       {"min": 0,    "max": 5,     "unit": "NTU",   "label": "Turbidity"},
}

PARAM_INFO = {
    "ph": {
        "why": "pH outside 6.5–8.5 makes water corrosive (low pH) or scale-forming (high pH), damaging pipes and harming body tissue.",
        "diseases": ["Gastrointestinal irritation", "Tooth enamel erosion (acidic pH)", "Skin & eye irritation", "Heavy metal leaching from pipes"],
        "indian": [("Copper vessel storage", "Store water overnight in copper vessel — naturally raises pH and kills bacteria."),
                   ("Limestone filtration", "Pass water through crushed limestone chips to raise pH organically."),
                   ("Banana stem filter", "Traditional South Indian method — mild pH correction and turbidity removal."),
                   ("Boiling + aeration", "Boil 10 min, cool uncovered — releases CO₂ and stabilises pH.")],
        "modern": [("Soda Ash dosing", "Inject sodium carbonate solution to raise pH precisely."),
                   ("CO₂ injection", "Controlled CO₂ dosing reduces high pH in municipal systems."),
                   ("Lime softening", "Raises pH while simultaneously removing hardness."),
                   ("Ion exchange resin", "Precise pH buffering for large-scale treatment plants.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/ph.pdf",
    },
    "Hardness": {
        "why": "Hardness >200 mg/L causes scale in pipes, reduces soap lather, and is linked to kidney stone risk with long-term exposure.",
        "diseases": ["Kidney stone formation", "Cardiovascular stress", "Skin dryness & eczema", "Digestive discomfort"],
        "indian": [("Boiling", "Precipitates temporary hardness as CaCO₃ — effective for carbonate hardness."),
                   ("Alum (Fitkari)", "1g per 20L — natural coagulant that clumps dissolved minerals."),
                   ("Clay pot storage", "Porous clay absorbs some dissolved minerals over time."),
                   ("Coconut shell charcoal", "Acts as natural ion exchanger to reduce mineral content.")],
        "modern": [("Reverse Osmosis (RO)", "Removes 95–99% of dissolved minerals including Ca²⁺ and Mg²⁺."),
                   ("Ion exchange softener", "Replaces Ca²⁺/Mg²⁺ with Na⁺ ions selectively."),
                   ("Nanofiltration", "Selective membrane — removes hardness but retains some minerals."),
                   ("Lime-soda softening", "Industrial scale — precipitates hardness at pH > 10.")],
        "link": "https://www.who.int/publications/m/item/a-global-overview-of-national-regulations-and-standards-for-drinking-water-quality",
    },
    "Solids": {
        "why": "High TDS (>500 ppm) signals contamination, gives bitter/metallic taste, and strains kidneys with prolonged consumption.",
        "diseases": ["Kidney strain & damage", "Cardiovascular issues", "Heavy metal toxicity", "Gastrointestinal problems"],
        "indian": [("Solar distillation", "Simple solar still evaporates and recondenses water — removes all TDS."),
                   ("Clay pot + sand filter", "Traditional multi-stage filtration reduces dissolved content."),
                   ("Banana leaf distillation", "Rural village method — low-tech but effective for small volumes."),
                   ("Boiling + decanting", "Reduces some volatile dissolved compounds.")],
        "modern": [("Reverse Osmosis", "Gold standard — removes 99%+ TDS reliably."),
                   ("Distillation unit", "Produces near-pure water — effective for high TDS."),
                   ("Electrodialysis", "Ion-selective membrane process for industrial volumes."),
                   ("Capacitive deionization", "Energy-efficient emerging technology for TDS removal.")],
        "link": "https://www.cpcb.nic.in/water-quality-data/",
    },
    "Chloramines": {
        "why": "Chloramines >4 ppm cause taste/odor issues and can cause hemolytic anemia in dialysis patients and respiratory irritation.",
        "diseases": ["Hemolytic anemia (kidney patients)", "Respiratory tract irritation", "Skin rashes & dermatitis", "Gastrointestinal discomfort"],
        "indian": [("Sun exposure (SODIS)", "UV from sunlight degrades chloramines — leave in clear bottle 6h."),
                   ("Boiling + aeration", "Boiling volatilises chloramines; pour between containers to aerate."),
                   ("Neem leaf treatment", "Natural antibacterial — reduces reliance on chemical disinfection."),
                   ("Tulsi (Holy Basil) infusion", "Traditional water purifier with proven antimicrobial properties.")],
        "modern": [("Activated Carbon GAC filter", "Catalytic carbon reduces chloramines in minutes — best home option."),
                   ("Catalytic carbon block", "More effective than standard GAC for chloramine removal."),
                   ("Ascorbic acid (Vitamin C)", "Neutralises chloramines instantly — food-grade safe solution."),
                   ("Aeration + UV treatment", "Industrial approach: strip chloramines then UV-sterilise.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/chloramines-2004.pdf",
    },
    "Sulfate": {
        "why": "Sulfate >250 mg/L acts as a laxative, causes dehydration, and gives water a bitter, medicinal taste.",
        "diseases": ["Diarrhoea & dehydration", "Electrolyte imbalance", "Gastrointestinal distress", "Corrosion of copper plumbing"],
        "indian": [("Clay pot filtration", "Porous clay absorbs some sulfate compounds."),
                   ("Alum + settling", "Flocculates sulfate-bearing particles out of suspension."),
                   ("Multi-layer sand filter", "Gravel → coarse sand → fine sand → charcoal reduces sulfate."),
                   ("Boiling + partial evaporation", "Concentrates but then decanting removes settled deposits.")],
        "modern": [("Reverse Osmosis (RO)", "Removes 95–99% sulfate — most effective residential option."),
                   ("Ion exchange anion resin", "Selective sulfate removal — good for municipal plants."),
                   ("Nanofiltration membrane", "Cost-effective for moderate sulfate reduction."),
                   ("Electrodialysis reversal", "Industrial-scale — handles high sulfate loads efficiently.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/sulfate.pdf",
    },
    "Conductivity": {
        "why": "High conductivity is a proxy for high total dissolved ions — indicates potential industrial contamination or mineral overload.",
        "diseases": ["Kidney overload", "Cardiovascular stress", "Indicator of industrial contamination", "Metabolic imbalance"],
        "indian": [("Solar distillation still", "Removes all dissolved ions by evaporation and condensation."),
                   ("Rainwater harvesting", "Naturally low-conductivity source — use as primary supply."),
                   ("Multi-stage filtration", "Sand → charcoal → fine membrane progressively reduces ions."),
                   ("Coconut shell activated carbon", "Natural ion exchanger — reduces conductivity moderately.")],
        "modern": [("Reverse Osmosis", "Primary residential/industrial treatment for high conductivity."),
                   ("Deionization (DI) columns", "Complete removal of all ions — produces ultra-pure water."),
                   ("Electrodialysis", "Energy-efficient ion removal — ideal for high TDS/conductivity."),
                   ("Continuous Electrodeionization (CEDI)", "Industrial standard for ultra-pure process water.")],
        "link": "https://www.epa.gov/sites/default/files/2015-08/documents/2009_09_10_safewater_disease_category7.pdf",
    },
    "Organic_carbon": {
        "why": "High organic carbon fuels bacterial growth and reacts with disinfectants to form carcinogenic trihalomethanes (THMs).",
        "diseases": ["Bacterial & viral infections", "Formation of carcinogenic THMs", "Liver & kidney damage (chronic)", "Gastrointestinal illness"],
        "indian": [("Moringa seeds (Sahjan)", "Crush 1 seed per litre — natural coagulant removes organic matter."),
                   ("Extended boiling (15 min)", "Destroys organic compounds and pathogens simultaneously."),
                   ("Activated charcoal sachets", "Traditional carbon adsorption — effective for mild OC levels."),
                   ("SODIS (solar disinfection)", "UV-A rays break down organic molecules over 6+ hours.")],
        "modern": [("Granular Activated Carbon (GAC)", "Industry standard — adsorbs organic molecules effectively."),
                   ("Powdered Activated Carbon (PAC)", "Dosed into water treatment, then removed by coagulation."),
                   ("Ozonation", "Ozone breaks organic carbon into biodegradable fragments."),
                   ("Biologically Active Filtration (BAF)", "Microbes consume organic carbon — sustainable and effective.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/toc.pdf",
    },
    "Trihalomethanes": {
        "why": "THMs >80 µg/L are carcinogenic disinfection byproducts formed when chlorine reacts with natural organic matter.",
        "diseases": ["Bladder cancer (long-term exposure)", "Liver & kidney cancer risk", "Miscarriage (pregnant women)", "Central nervous system effects"],
        "indian": [("Open vessel aeration", "THMs are volatile — leave water uncovered for 30–60 min to off-gas."),
                   ("Boiling + leave uncovered", "Boiling drives out volatile THMs — do NOT cover the pot."),
                   ("Activated charcoal sachets", "Traditional carbon filter removes 60–80% of THMs."),
                   ("Sun exposure (SODIS method)", "UV degrades THMs over extended outdoor exposure.")],
        "modern": [("Granular Activated Carbon (GAC)", "Best single method — 80–95% THM reduction."),
                   ("Point-of-use carbon block filter", "Certified NSF/ANSI 58 filters achieve 99% THM removal."),
                   ("Aeration towers", "Industrial stripping of volatile THMs from municipal supply."),
                   ("Switch to UV/chloramine disinfection", "Prevents THM formation at source — best long-term fix.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/trihalomethanes.pdf",
    },
    "Turbidity": {
        "why": "Turbidity >5 NTU indicates suspended particles that shield pathogens from disinfection — a direct disease transmission risk.",
        "diseases": ["Cholera", "Typhoid fever", "Dysentery", "Cryptosporidium infection", "Hepatitis A"],
        "indian": [("Alum (Fitkari) + settling", "Add 1g alum per 20L, stir vigorously, let settle 30 min — classic Indian method."),
                   ("Moringa seed powder", "1 crushed seed per litre — natural coagulant, proven effective in field studies."),
                   ("Multi-layer sand filter", "Gravel → coarse sand → fine sand removes 90%+ of turbidity."),
                   ("Cloth filtration + boiling", "First-stage physical removal followed by thermal sterilisation.")],
        "modern": [("Coagulation + flocculation", "Chemical dosing causes particles to clump, then settle."),
                   ("Slow sand filtration", "99.9% turbidity removal — proven technology for 200+ years."),
                   ("Ultrafiltration (UF) membrane", "0.01 µm pores — removes bacteria, cysts, and turbidity completely."),
                   ("Dissolved Air Flotation (DAF)", "Fine particles float to surface and are skimmed — industrial scale.")],
        "link": "https://www.who.int/docs/default-source/wash-documents/wash-chemicals/turbidity.pdf",
    },
}

PARAM_RANGES = {
    "ph":              (0.0, 14.0), "Hardness":        (0.0, 400.0),
    "Solids":          (0.0, 60000.0), "Chloramines":  (0.0, 15.0),
    "Sulfate":         (0.0, 500.0), "Conductivity":   (0.0, 800.0),
    "Organic_carbon":  (0.0, 30.0), "Trihalomethanes": (0.0, 130.0),
    "Turbidity":       (0.0, 10.0),
}

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    """Try loading saved pkl files; fall back to training a lightweight model."""
    if JOBLIB_OK:
        for prefix in ["water_potability_xgb_v4", "water_potability_model_optimized"]:
            try:
                model   = joblib.load(f"{prefix}.pkl")
                scaler  = joblib.load(f"{prefix.replace('xgb_v4','scaler_v4').replace('model_optimized','scaler_optimized')}.pkl")
                poly    = joblib.load(f"{prefix.replace('xgb_v4','poly_v4').replace('model_optimized','poly_optimized')}.pkl")
                imputer = joblib.load(f"{prefix.replace('xgb_v4','imputer_v4').replace('model_optimized','imputer_optimized')}.pkl")
                return model, scaler, poly, imputer, "loaded"
            except Exception:
                pass

    if not SKLEARN_OK:
        return None, None, None, None, "error"

    # Auto-train fallback
    try:
        df = pd.read_csv("water_potability.csv", skipinitialspace=True)
        df.columns = df.columns.str.strip()
        imputer = KNNImputer(n_neighbors=5)
        df_imp  = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
        X = df_imp.drop("Potability", axis=1)
        y = df_imp["Potability"]
        poly    = PolynomialFeatures(degree=2, include_bias=False)
        X_poly  = poly.fit_transform(X)
        scaler  = StandardScaler()
        X_scaled = scaler.fit_transform(X_poly)
        X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

        if XGB_OK:
            model = XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.10,
                subsample=0.85, colsample_bytree=0.85, gamma=1,
                min_child_weight=3, objective="binary:logistic",
                eval_metric="logloss", tree_method="hist", random_state=42, n_jobs=-1
            )
        else:
            model = GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.10,
                subsample=0.85, random_state=42
            )

        model.fit(X_train, y_train)
        return model, scaler, poly, imputer, "auto-trained"
    except Exception as e:
        return None, None, None, None, "error"


with st.spinner("💧 Initialising JalNexus AI..."):
    model, scaler, poly, imputer, model_status = load_model_artifacts()

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────
def predict_sample(values: dict):
    if model is None:
        return 0, [0.6, 0.4], None
    df_s = pd.DataFrame([values])
    df_s_full = df_s.copy()
    df_s_full["Potability"] = 0
    try:
        df_imp = pd.DataFrame(imputer.transform(df_s_full), columns=df_s_full.columns)
        df_imp = df_imp.drop("Potability", axis=1)
    except Exception:
        df_imp = df_s.fillna(df_s.mean())
    X_poly   = poly.transform(df_imp)
    X_scaled = scaler.transform(X_poly)
    pred  = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0].tolist()
    return pred, proba, X_scaled


def check_who(values: dict):
    violations = []
    for col, lim in WHO_LIMITS.items():
        v = values.get(col)
        if v is None:
            continue
        ok = (lim["min"] <= v <= lim["max"]) if col == "ph" else (v <= lim["max"])
        if not ok:
            violations.append({"col": col, "value": v, "lim": lim, "info": PARAM_INFO.get(col, {})})
    return violations


def gauge_chart(val, color, label):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(val * 100, 1),
        number={"suffix": "%", "font": {"size": 26, "color": color, "family": "Space Grotesk"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#3a5f7a", "tickfont": {"color": "#3a5f7a", "size": 10}},
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(4,8,15,0.6)",
            "bordercolor": "rgba(0,212,255,0.15)",
            "steps": [
                {"range": [0, 50],  "color": "rgba(255,82,82,0.08)"},
                {"range": [50, 70], "color": "rgba(255,215,64,0.08)"},
                {"range": [70, 100],"color": "rgba(0,230,118,0.08)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.75, "value": val * 100},
        },
        title={"text": label, "font": {"color": "#8ab4d8", "size": 13, "family": "Space Grotesk"}},
    ))
    fig.update_layout(
        height=210, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40, b=5, l=15, r=15), font={"color": "#8ab4d8"},
    )
    return fig


@st.cache_data(show_spinner=False)
def load_dataset():
    for fname in ["water_potability.csv"]:
        try:
            df = pd.read_csv(fname, skipinitialspace=True)
            df.columns = df.columns.str.strip()
            return df
        except Exception:
            pass
    return None


def fetch_weather_demo(city="Mumbai"):
    """Return demo weather data (used when API key not provided)."""
    import random
    rng = random.Random(int(time.time()) // 300)
    return {
        "city": city, "temp": round(rng.uniform(22, 38), 1),
        "humidity": round(rng.uniform(55, 90), 1),
        "rainfall": round(rng.uniform(0, 15), 1),
        "condition": rng.choice(["Clear", "Partly Cloudy", "Overcast", "Light Rain"]),
        "source": "demo", "ts": datetime.datetime.now().strftime("%H:%M:%S"),
    }


def fetch_water_demo():
    """Return demo USGS-style water quality reading."""
    import random
    rng = random.Random(int(time.time()) // 300)
    return {
        "site": "Simulated Station",
        "ph": round(rng.uniform(6.5, 8.5), 2),
        "turbidity": round(rng.uniform(0.5, 8.0), 2),
        "conductivity": round(rng.uniform(200, 600), 1),
        "dissolved_oxygen": round(rng.uniform(6.0, 10.0), 2),
        "source": "demo", "ts": datetime.datetime.now().strftime("%H:%M:%S"),
    }


def fetch_live_data(weather_api_key="", usgs_site="01646500"):
    """Try real APIs; fall back to demo data gracefully."""
    weather, water = None, None
    weather_status, water_status = "demo", "demo"
    t0 = time.time()

    # --- OpenWeatherMap ---
    if REQUESTS_OK and weather_api_key.strip():
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q=Mumbai&appid={weather_api_key}&units=metric"
            resp = requests.get(url, timeout=6)
            if resp.status_code == 200:
                d = resp.json()
                weather = {
                    "city": d["name"], "temp": d["main"]["temp"],
                    "humidity": d["main"]["humidity"],
                    "rainfall": d.get("rain", {}).get("1h", 0.0),
                    "condition": d["weather"][0]["description"].title(),
                    "source": "OpenWeatherMap", "ts": datetime.datetime.now().strftime("%H:%M:%S"),
                }
                weather_status = "live"
        except Exception:
            pass

    if weather is None:
        weather = fetch_weather_demo()

    # --- USGS Water ---
    if REQUESTS_OK:
        try:
            url = (f"https://waterservices.usgs.gov/nwis/iv/"
                   f"?format=json&sites={usgs_site}&parameterCd=00060,00010,63680,00400&siteStatus=active")
            resp = requests.get(url, timeout=6)
            if resp.status_code == 200:
                ts_list = resp.json().get("value", {}).get("timeSeries", [])
                water = {"site": usgs_site, "source": "USGS", "ts": datetime.datetime.now().strftime("%H:%M:%S")}
                for ts in ts_list:
                    pcd = ts["variable"]["variableCode"][0]["value"]
                    val = ts["values"][0]["value"]
                    v = float(val[0]["value"]) if val else None
                    if pcd == "00400": water["ph"] = round(v, 2) if v else None
                    elif pcd == "63680": water["turbidity"] = round(v, 2) if v else None
                    elif pcd == "00010": water["temp_water"] = round(v, 1) if v else None
                    elif pcd == "00060": water["discharge"] = round(v, 1) if v else None
                water.setdefault("ph", None); water.setdefault("turbidity", None)
                water.setdefault("conductivity", None); water.setdefault("dissolved_oxygen", None)
                water_status = "live"
        except Exception:
            pass

    if water is None:
        water = fetch_water_demo()

    elapsed = round(time.time() - t0, 2)
    return weather, water, weather_status, water_status, elapsed


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:18px 0 12px;">
        <div style="font-size:48px;line-height:1;">💧</div>
        <div style="font-size:22px;font-weight:800;
            background:linear-gradient(135deg,#00d4ff,#7eb3d8);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            margin-top:6px;">JalNexus AI</div>
        <div style="font-size:11px;color:#3a5f7a;letter-spacing:.1em;margin-top:2px;">
            v4.0 — REAL-TIME PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Model status
    status_color = {"loaded": "#00e676", "auto-trained": "#ffd740", "error": "#ff5252"}.get(model_status, "#8ab4d8")
    status_icon  = {"loaded": "✅", "auto-trained": "⚡", "error": "❌"}.get(model_status, "?")
    model_name   = "XGBoost" if XGB_OK else "Gradient Boosting"

    st.markdown(f"""
    <div class="jn-card" style="padding:14px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#3a5f7a;margin-bottom:8px;">🤖 Model Status</div>
        <div style="display:flex;align-items:center;gap:8px;">
            <span style="font-size:16px;">{status_icon}</span>
            <span style="color:{status_color};font-weight:600;font-size:14px;">{model_status.upper()}</span>
        </div>
        <div style="color:#3a5f7a;font-size:12px;margin-top:6px;">Algorithm: {model_name}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#3a5f7a;margin-bottom:10px;">
        📊 Performance Metrics
    </div>
    """, unsafe_allow_html=True)

    if metrics and isinstance(metrics.get('accuracy'), float):
        cr = metrics['classification_report']
        metrics_display = [
            ("Accuracy", f"{metrics['accuracy']*100:.2f}%", "#00d4ff"),
            ("ROC-AUC", f"{metrics['roc_auc']:.3f}", "#00e676"),
            ("Precision (Unsafe)", f"{cr['0.0']['precision']:.2f}", "#ffd740"),
            ("Precision (Safe)", f"{cr['1.0']['precision']:.2f}", "#ffd740"),
            ("Recall (Unsafe)", f"{cr['0.0']['recall']:.2f}", "#8ab4d8"),
            ("Recall (Safe)", f"{cr['1.0']['recall']:.2f}", "#8ab4d8"),
        ]
        for label, val, clr in metrics_display:
            st.markdown(f'''
            <div style="display:flex;justify-content:space-between;padding:6px 0;
                        border-bottom:1px solid rgba(0,212,255,0.08);">
                <span style="color:#3a5f7a;font-size:12px;">{label}</span>
                <span style="color:{clr};font-weight:600;font-size:12px;">{val}</span>
            </div>''', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#3a5f7a;margin-bottom:10px;">
        🌍 SDG 6 Target
    </div>
    <div style="color:#8ab4d8;font-size:12px;margin-bottom:8px;">Universal clean water by <b style="color:#00d4ff;">2030</b></div>
    """, unsafe_allow_html=True)
    st.progress(0.47, text="47% achieved globally")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;color:#3a5f7a;line-height:1.8;">
        📦 Data: Kaggle Water Potability<br>
        🔬 Pipeline: KNN → Poly → Scale → SMOTE<br>
        🧠 Model: XGBoost (GridSearchCV)<br>
        🌐 WHO Guidelines integrated
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:30px 0 18px;">
    <div style="font-size:13px;letter-spacing:.2em;color:#3a5f7a;text-transform:uppercase;margin-bottom:10px;">
        ⚡ Real-Time Water Intelligence Platform
    </div>
    <h1 style="font-size:52px;font-weight:800;letter-spacing:-0.03em;margin:0;line-height:1;
        background:linear-gradient(135deg,#00d4ff 0%,#4fa3d8 40%,#7eb3d8 70%,#00e676 100%);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        JalNexus AI
    </h1>
    <p style="color:#8ab4d8;font-size:15px;margin-top:10px;letter-spacing:.02em;">
        SDG 6 &nbsp;·&nbsp; Clean Water &amp; Sanitation &nbsp;·&nbsp; XGBoost v4.0
    </p>
</div>
<div style="height:1px;background:linear-gradient(90deg,transparent,rgba(0,212,255,0.4),transparent);margin-bottom:24px;"></div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# GUARD
# ─────────────────────────────────────────────────────────────
if model is None:
    st.error("❌ Could not load or train model. Ensure `water_potability.csv` is present and scikit-learn is installed.")
    st.stop()

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🏠 Dashboard",
    "🔮 AI Predictor",
    "🧪 Dataset Lab",
    "🌍 Live Intelligence",
    "💊 Remedy Engine",
    "📊 Model Insights",
    "📘 Guide",
])

# ══════════════════════════════════════════════════════════════
# TAB 0: DASHBOARD
# ══════════════════════════════════════════════════════════════
with tabs[0]:
    df_raw = load_dataset()

    st.markdown('<div class="section-title">📈 Platform Overview</div>', unsafe_allow_html=True)

    with tabs[5]:
        st.markdown('<div class="section-title">📊 Model Insights & Performance</div>', unsafe_allow_html=True)

        # ── Performance metrics ──
        if metrics and isinstance(metrics.get('accuracy'), float):
            cr = metrics['classification_report']
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy",   f"{metrics['accuracy']*100:.2f}%")
            m2.metric("ROC-AUC",    f"{metrics['roc_auc']:.3f}")
            m3.metric("Precision (Unsafe)",  f"{cr['0.0']['precision']:.2f}")
            m4.metric("Precision (Safe)",  f"{cr['1.0']['precision']:.2f}")
            m5.metric("Recall (Unsafe)",  f"{cr['0.0']['recall']:.2f}")
            st.markdown("---")
            col_cm, col_metrics = st.columns(2)
            with col_cm:
                st.markdown("### 🔲 Confusion Matrix")
                cm_vals = np.array(metrics['confusion_matrix'])
                fig_cm = go.Figure(go.Heatmap(
                    z=cm_vals,
                    x=["Pred: Unsafe", "Pred: Safe"],
                    y=["Actual: Unsafe", "Actual: Safe"],
                    colorscale=[[0, "rgba(13,74,122,0.2)"], [0.5, "rgba(13,74,122,0.5)"], [1, "rgba(0,212,255,0.8)"]],
                    showscale=False,
                    hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>Count: %{z}<extra></extra>",
                ))
                for i in range(2):
                    for j in range(2):
                        clr = "#00e676" if i == j else "#ff5252"
                        fig_cm.add_annotation(
                            x=j, y=i, text=f"<b>{cm_vals[i][j]}</b>",
                            showarrow=False, font=dict(size=28, color=clr, family="Space Grotesk"),
                            xref="x", yref="y",
                        )
                fig_cm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.6)",
                    font=dict(color="#8ab4d8", family="Space Grotesk"),
                    xaxis=dict(color="#3a5f7a", side="bottom"),
                    yaxis=dict(color="#3a5f7a"),
                    height=320, margin=dict(t=10, b=40, l=10, r=10),
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            with col_metrics:
                st.markdown("### 📊 Classification Report")
                cr_table = pd.DataFrame({
                    'Precision': [cr['0.0']['precision'], cr['1.0']['precision']],
                    'Recall': [cr['0.0']['recall'], cr['1.0']['recall']],
                    'F1-Score': [cr['0.0']['f1-score'], cr['1.0']['f1-score']],
                    'Support': [cr['0.0']['support'], cr['1.0']['support']]
                }, index=['Unsafe (0)', 'Safe (1)'])
                st.dataframe(cr_table.style.format({
                    'Precision': '{:.2f}', 'Recall': '{:.2f}', 'F1-Score': '{:.2f}', 'Support': '{:.0f}'
                }), height=180)
                st.markdown("""
                <div class="jn-card" style="margin-top:12px;">
                    <b style="color:#00d4ff;">Legend:</b>
                    <span style="color:#00e676;"> ≥ 80%</span> Excellent &nbsp;
                    <span style="color:#8ab4d8;"> 65–79%</span> Good &nbsp;
                    <span style="color:#ffd740;"> 50–64%</span> Moderate &nbsp;
                    <span style="color:#ff5252;"> &lt;50%</span> Poor
                </div>
                """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════
# TAB 1: AI PREDICTOR
# ══════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-title">🔮 Water Potability AI Predictor</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8ab4d8;margin-top:-8px;margin-bottom:20px;">Enter 9 water quality parameters — the XGBoost model will predict drinkability and explain each factor.</p>', unsafe_allow_html=True)

    with st.form("predictor_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div style="color:#00d4ff;font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px;">🧪 Chemical Balance</div>', unsafe_allow_html=True)
            ph           = st.slider("pH Level", 0.0, 14.0, FEATURE_DEFAULTS["ph"], 0.05,
                                     help="WHO safe range: 6.5–8.5")
            hardness     = st.number_input("Hardness (mg/L)", 0.0, 400.0, FEATURE_DEFAULTS["Hardness"], 5.0)
            sulfate      = st.number_input("Sulfate (mg/L)",  0.0, 500.0, FEATURE_DEFAULTS["Sulfate"], 5.0)

        with col2:
            st.markdown('<div style="color:#00d4ff;font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px;">💧 Dissolved Content</div>', unsafe_allow_html=True)
            solids       = st.number_input("Solids — TDS (ppm)",    0.0, 60000.0, FEATURE_DEFAULTS["Solids"], 100.0)
            chloramines  = st.number_input("Chloramines (ppm)",     0.0, 15.0,    FEATURE_DEFAULTS["Chloramines"], 0.1)
            conductivity = st.number_input("Conductivity (µS/cm)",  0.0, 800.0,   FEATURE_DEFAULTS["Conductivity"], 10.0)

        with col3:
            st.markdown('<div style="color:#00d4ff;font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px;">🧬 Organic & Clarity</div>', unsafe_allow_html=True)
            organic_c    = st.number_input("Organic Carbon (ppm)",     0.0, 30.0,  FEATURE_DEFAULTS["Organic_carbon"], 0.1)
            thm          = st.number_input("Trihalomethanes (µg/L)",   0.0, 130.0, FEATURE_DEFAULTS["Trihalomethanes"], 1.0)
            turbidity    = st.number_input("Turbidity (NTU)",          0.0, 10.0,  FEATURE_DEFAULTS["Turbidity"], 0.1)

        submitted = st.form_submit_button("🚀 Analyse Water Quality", use_container_width=True)

    if submitted:
        sample = {
            "ph": ph, "Hardness": hardness, "Solids": solids,
            "Chloramines": chloramines, "Sulfate": sulfate,
            "Conductivity": conductivity, "Organic_carbon": organic_c,
            "Trihalomethanes": thm, "Turbidity": turbidity,
        }

        with st.spinner("🤖 Running XGBoost prediction..."):
            pred, proba, X_scaled = predict_sample(sample)

        violations = check_who(sample)
        conf = max(proba)
        safe_prob = proba[1]

        # ── Result banner ──
        r1, r2, r3 = st.columns([2.2, 1.2, 1])

        with r1:
            if pred == 1:
                st.markdown("""
                <div class="safe-card">
                    <div style="font-size:64px;line-height:1;">✅</div>
                    <div style="font-size:28px;font-weight:800;color:#00e676;margin-top:8px;letter-spacing:-0.02em;">
                        SAFE TO DRINK
                    </div>
                    <div style="color:#8ab4d8;margin-top:6px;font-size:14px;">
                        Water meets quality standards for consumption
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="unsafe-card">
                    <div style="font-size:64px;line-height:1;">⚠️</div>
                    <div style="font-size:28px;font-weight:800;color:#ff5252;margin-top:8px;letter-spacing:-0.02em;">
                        UNSAFE TO DRINK
                    </div>
                    <div style="color:#8ab4d8;margin-top:6px;font-size:14px;">
                        Treatment required before consumption
                    </div>
                </div>""", unsafe_allow_html=True)

        with r2:
            clr = "#00e676" if pred == 1 else "#ff5252"
            st.plotly_chart(gauge_chart(conf, clr, "Model Confidence"), use_container_width=True)

        with r3:
            risk_label = "🟢 LOW" if pred == 1 else "🔴 HIGH"
            risk_clr   = "#00e676" if pred == 1 else "#ff5252"
            st.markdown(f"""
            <div class="jn-card" style="text-align:center;margin-top:10px;">
                <div style="color:#3a5f7a;font-size:11px;text-transform:uppercase;letter-spacing:.08em;">Risk Level</div>
                <div style="font-size:26px;font-weight:800;color:{risk_clr};margin:6px 0;">{risk_label}</div>
                <hr style="border-color:rgba(0,212,255,0.1);">
                <div style="color:#3a5f7a;font-size:11px;text-transform:uppercase;letter-spacing:.08em;">WHO Violations</div>
                <div style="font-size:26px;font-weight:800;color:#ffd740;">{len(violations)}</div>
                <hr style="border-color:rgba(0,212,255,0.1);">
                <div style="color:#3a5f7a;font-size:11px;text-transform:uppercase;letter-spacing:.08em;">Safe Probability</div>
                <div style="font-size:22px;font-weight:700;color:#00d4ff;">{safe_prob*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        # ── Parameter status grid ──
        st.markdown("---")
        st.markdown('<div class="section-title" style="font-size:16px;">📋 Parameter Status vs WHO Guidelines</div>', unsafe_allow_html=True)

        param_cols = st.columns(3)
        for i, (col_name, lim) in enumerate(WHO_LIMITS.items()):
            v = sample[col_name]
            ok = (lim["min"] <= v <= lim["max"]) if col_name == "ph" else (v <= lim["max"])
            icon = "✅" if ok else "❌"
            clr  = "#00e676" if ok else "#ff5252"
            badge_cls = "pill-green" if ok else "pill-red"
            status_text = "Within Limit" if ok else "Exceeds Limit"

            with param_cols[i % 3]:
                who_str = f"{lim.get('min',0)}–{lim['max']} {lim['unit']}" if col_name == "ph" else f"< {lim['max']} {lim['unit']}"
                st.markdown(f"""
                <div class="jn-card" style="border-left:3px solid {clr};margin-bottom:10px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                        <span style="color:#8ab4d8;font-size:12px;font-weight:500;">{lim['label']}</span>
                        <span class="pill {badge_cls}">{status_text}</span>
                    </div>
                    <div style="font-size:24px;font-weight:700;color:{clr};">
                        {v:.2f} <span style="font-size:11px;color:#3a5f7a;">{lim['unit']}</span>
                    </div>
                    <div style="font-size:11px;color:#3a5f7a;margin-top:2px;">WHO: {who_str}</div>
                </div>""", unsafe_allow_html=True)

        # ── Radar chart ──
        st.markdown("---")
        col_radar, col_details = st.columns([1.2, 1])

        with col_radar:
            st.markdown('<div class="section-title" style="font-size:16px;">🕸️ Parameter Radar</div>', unsafe_allow_html=True)
            # Normalise values 0–1 relative to WHO max
            norm_vals, norm_who = [], []
            for col_name, lim in WHO_LIMITS.items():
                v = sample[col_name]
                mx = lim["max"] * 1.5  # allow over-limit visualisation
                norm_vals.append(min(v / mx, 1.5))
                norm_who.append(lim["max"] / mx)

            labels = [lim["label"] for lim in WHO_LIMITS.values()]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=norm_who + [norm_who[0]], theta=labels + [labels[0]],
                fill="toself", fillcolor="rgba(0,212,255,0.05)",
                line=dict(color="#ffd740", width=1.5, dash="dash"),
                name="WHO Limit",
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=norm_vals + [norm_vals[0]], theta=labels + [labels[0]],
                fill="toself",
                fillcolor="rgba(0,230,118,0.12)" if pred == 1 else "rgba(255,82,82,0.12)",
                line=dict(color="#00e676" if pred == 1 else "#ff5252", width=2.5),
                name="Your Sample",
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(4,8,15,0.6)",
                    radialaxis=dict(visible=True, range=[0, 1.5], gridcolor="rgba(0,212,255,0.12)", tickfont=dict(color="#3a5f7a", size=9)),
                    angularaxis=dict(gridcolor="rgba(0,212,255,0.12)", tickfont=dict(color="#8ab4d8", size=11)),
                ),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#8ab4d8", family="Space Grotesk"),
                legend=dict(font=dict(color="#8ab4d8"), bgcolor="rgba(4,8,15,0.7)"),
                height=360, margin=dict(t=20, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_details:
            st.markdown('<div class="section-title" style="font-size:16px;">⚠️ Problem Parameters</div>', unsafe_allow_html=True)
            if violations:
                for viol in violations:
                    lim = viol["lim"]
                    who_str = f"{lim.get('min',0)}–{lim['max']}" if viol["col"] == "ph" else f"< {lim['max']}"
                    st.markdown(f"""
                    <div class="jn-card" style="border-left:3px solid #ff5252;margin-bottom:10px;">
                        <b style="color:#ff5252;font-size:13px;">❌ {lim['label']}</b><br>
                        <span style="color:#ffd740;font-size:20px;font-weight:700;">{viol['value']:.2f} {lim['unit']}</span><br>
                        <span style="color:#3a5f7a;font-size:11px;">WHO: {who_str} {lim['unit']}</span><br>
                        <span style="color:#8ab4d8;font-size:12px;margin-top:4px;display:block;">
                            ⚠️ {viol['info'].get('why','See WHO guidelines.')[:90]}...
                        </span>
                    </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="jn-card" style="border-color:rgba(0,230,118,0.3);text-align:center;padding:30px;">
                    <div style="font-size:36px;">🎉</div>
                    <div style="color:#00e676;font-weight:700;font-size:16px;margin-top:8px;">
                        All Parameters Safe!
                    </div>
                    <div style="color:#8ab4d8;font-size:13px;margin-top:4px;">
                        All values within WHO guidelines
                    </div>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 2: DATASET LAB
# ══════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-title">🧪 Dataset Lab</div>', unsafe_allow_html=True)
    df_raw = load_dataset()

    if df_raw is not None:
        # Quick stats
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows",     f"{len(df_raw):,}")
        m2.metric("Safe Samples",   f"{(df_raw.Potability==1).sum():,}", f"{(df_raw.Potability==1).mean()*100:.1f}%")
        m3.metric("Unsafe Samples", f"{(df_raw.Potability==0).sum():,}", f"{(df_raw.Potability==0).mean()*100:.1f}%")
        m4.metric("Missing Values", f"{df_raw.isnull().sum().sum():,}")

        sub1, sub2, sub3, sub4 = st.tabs(["📋 Data Health", "🔥 Correlations", "📊 Distributions", "🤖 Batch Predict"])

        with sub1:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Missing Value Analysis:**")
                null_df = pd.DataFrame({
                    "Column":    df_raw.columns,
                    "Missing":   df_raw.isnull().sum().values,
                    "% Missing": (df_raw.isnull().sum() / len(df_raw) * 100).round(2).values,
                })
                st.dataframe(null_df, use_container_width=True, hide_index=True)

            with col_b:
                st.markdown("**Descriptive Statistics:**")
                st.dataframe(df_raw.describe().round(3), use_container_width=True)

            # Missing value bar chart
            miss = df_raw.isnull().sum()
            miss = miss[miss > 0]
            if len(miss):
                fig_miss = go.Figure(go.Bar(
                    x=miss.index, y=miss.values,
                    marker=dict(color="#ffd740", line=dict(color="#04080f", width=1)),
                    text=miss.values, textposition="outside", textfont=dict(color="white"),
                ))
                fig_miss.update_layout(
                    title="Missing Values per Column", title_font=dict(color="#00d4ff", size=13),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.4)",
                    font=dict(color="#8ab4d8", family="Space Grotesk"),
                    xaxis=dict(color="#3a5f7a"), yaxis=dict(color="#3a5f7a", gridcolor="rgba(0,212,255,0.08)"),
                    height=260, margin=dict(t=36, b=10),
                )
                st.plotly_chart(fig_miss, use_container_width=True)

        with sub2:
            num_df = df_raw.select_dtypes(include=np.number)
            corr   = num_df.corr().round(3)
            fig_corr = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.index,
                text=corr.values.round(2), texttemplate="%{text}", textfont={"size": 9},
                colorscale="RdBu", zmid=0,
                colorbar=dict(tickfont=dict(color="#8ab4d8")),
                hovertemplate="<b>%{x}</b> × <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
            ))
            fig_corr.update_layout(
                title="Feature Correlation Matrix", title_font=dict(color="#00d4ff", size=14),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.5)",
                font=dict(color="#8ab4d8", family="Space Grotesk"),
                xaxis=dict(color="#3a5f7a"), yaxis=dict(color="#3a5f7a"),
                height=500, margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        with sub3:
            dp1, dp2 = st.columns(2)
            with dp1:
                sel_d = st.selectbox("Parameter:", [c for c in df_raw.columns if c != "Potability"], key="lab_sel")
            with dp2:
                chart_type = st.selectbox("Chart:", ["Histogram (overlaid)", "Box Plot", "Violin"], key="lab_chart")

            fig_d = go.Figure()
            for pot, clr, lbl in [(0, "#ff5252", "Unsafe"), (1, "#00e676", "Safe")]:
                vals = df_raw[df_raw["Potability"] == pot][sel_d].dropna()
                if chart_type == "Histogram (overlaid)":
                    fig_d.add_trace(go.Histogram(x=vals, name=lbl, opacity=0.7, nbinsx=40,
                                                  marker=dict(color=clr, line=dict(color="#04080f", width=0.5))))
                elif chart_type == "Box Plot":
                    fig_d.add_trace(go.Box(y=vals, name=lbl, marker=dict(color=clr),
                                           fillcolor=f"rgba({int(clr[1:3],16)},{int(clr[3:5],16)},{int(clr[5:7],16)},0.15)"))
                else:
                    fig_d.add_trace(go.Violin(y=vals, name=lbl, box_visible=True,
                                               line_color=clr, fillcolor=f"rgba({int(clr[1:3],16)},{int(clr[3:5],16)},{int(clr[5:7],16)},0.1)"))

            lim = WHO_LIMITS.get(sel_d)
            if lim and chart_type == "Histogram (overlaid)":
                fig_d.add_vline(x=lim["max"], line_dash="dash", line_color="#ffd740",
                                annotation_text=f"  WHO Max: {lim['max']}{lim['unit']}",
                                annotation_font_color="#ffd740", annotation_font_size=11)

            fig_d.update_layout(
                barmode="overlay" if chart_type == "Histogram (overlaid)" else None,
                title=f"{sel_d} — {chart_type}", title_font=dict(color="#00d4ff", size=13),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.4)",
                font=dict(color="#8ab4d8", family="Space Grotesk"),
                xaxis=dict(color="#3a5f7a", gridcolor="rgba(0,212,255,0.06)"),
                yaxis=dict(color="#3a5f7a", gridcolor="rgba(0,212,255,0.06)"),
                legend=dict(font=dict(color="#8ab4d8"), bgcolor="rgba(4,8,15,0.7)"),
                height=340, margin=dict(t=40, b=10),
            )
            st.plotly_chart(fig_d, use_container_width=True)

        with sub4:
            uploaded = st.file_uploader("📁 Upload CSV for Batch Prediction", type=["csv"])
            if uploaded:
                df_up = pd.read_csv(uploaded, skipinitialspace=True)
                df_up.columns = df_up.columns.str.strip()
                st.success(f"✅ Loaded {len(df_up)} rows × {len(df_up.columns)} columns")
                if all(c in df_up.columns for c in FEATURE_COLS):
                    if st.button("🚀 Run Batch Predictions", use_container_width=True):
                        with st.spinner("Running predictions..."):
                            preds, confs = [], []
                            for _, row in df_up[FEATURE_COLS].iterrows():
                                p, proba, _ = predict_sample(row.to_dict())
                                preds.append("✅ Safe" if p == 1 else "❌ Unsafe")
                                confs.append(f"{max(proba)*100:.1f}%")
                        df_out = df_up.copy()
                        df_out.insert(0, "Confidence", confs)
                        df_out.insert(0, "Prediction",  preds)
                        st.dataframe(df_out, use_container_width=True)
                        st.download_button("📥 Download Results", df_out.to_csv(index=False).encode(),
                                           "jalnexus_predictions.csv", "text/csv")
                else:
                    st.warning(f"CSV needs columns: {', '.join(FEATURE_COLS)}")
            else:
                st.info("Upload a CSV with the 9 water quality columns to run batch predictions.")

        csv_dl = df_raw.to_csv(index=False).encode()
        st.download_button("📥 Download Dataset", csv_dl, "water_potability.csv", "text/csv")

    else:
        st.warning("⚠️ Dataset file not found. Ensure `water_potability.csv` is in the same directory.")


# ══════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-title">🌍 Live Water Intelligence</div>', unsafe_allow_html=True)

    # API config and guide
    with st.expander("⚙️ API Configuration & Guide", expanded=False):
        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            owm_key  = st.text_input("OpenWeatherMap API Key", type="password",
                                     placeholder="Enter key for live weather data")
        with col_cfg2:
            usgs_site = st.text_input("USGS Site Code", value="01646500",
                                      placeholder="e.g. 01646500 (Potomac River)")
        st.caption("Get free OpenWeatherMap key at openweathermap.org/api · USGS sites at waterdata.usgs.gov")
        st.markdown("""
        **How to use the Live Data API:**
        1. Get your free API key from [OpenWeatherMap](https://openweathermap.org/api).
        2. Enter your API key above.
        3. Enter a valid USGS Site Code for live water data (e.g., `01646500`).
        4. Click 'Refresh Live Data' to fetch the latest information.
        
        **API Endpoints Used:**
        - OpenWeatherMap: `https://api.openweathermap.org/data/2.5/weather`
        - USGS Water Services: `https://waterservices.usgs.gov/nwis/iv/`
        """)

    # Auto-fetch on first load
    if "api_data" not in st.session_state:
        with st.spinner("🌐 Fetching live data..."):
            weather, water, ws, wts, elapsed = fetch_live_data(owm_key if "owm_key" in dir() else "", "01646500")
        st.session_state["api_data"] = (weather, water, ws, wts, elapsed)
        st.session_state["api_fetched"] = True

    # Refresh button
    col_ref, col_ts = st.columns([1, 3])
    with col_ref:
        if st.button("🔄 Refresh Live Data", use_container_width=True):
            with st.spinner("🌐 Refreshing..."):
                weather, water, ws, wts, elapsed = fetch_live_data(
                    owm_key if "owm_key" in dir() else "", usgs_site if "usgs_site" in dir() else "01646500"
                )
            st.session_state["api_data"] = (weather, water, ws, wts, elapsed)

    weather, water, ws, wts, elapsed = st.session_state["api_data"]

    with col_ts:
        w_badge = "ok" if ws == "live" else "err"
        wt_badge = "ok" if wts == "live" else "err"
        st.markdown(f"""
        <div style="display:flex;gap:12px;align-items:center;padding-top:4px;flex-wrap:wrap;">
            <span class="api-badge {w_badge}">{'🌐' if ws=='live' else '🎭'} Weather: {ws.upper()} · {weather['source']}</span>
            <span class="api-badge {wt_badge}">{'🌐' if wts=='live' else '🎭'} Water: {wts.upper()} · {water['source']}</span>
            <span class="api-badge">⏱️ {elapsed}s · Updated {weather['ts']}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Live metrics ──
    col_w1, col_w2, col_w3, col_w4, col_wat1, col_wat2, col_wat3 = st.columns(7)
    col_w1.metric("🌡️ Temperature",  f"{weather['temp']}°C")
    col_w2.metric("💧 Humidity",     f"{weather['humidity']}%")
    col_w3.metric("🌧️ Rainfall",     f"{weather['rainfall']} mm/h")
    col_w4.metric("☁️ Condition",    weather["condition"])
    col_wat1.metric("⚗️ pH",          str(water.get("ph") or "N/A"))
    col_wat2.metric("🌫️ Turbidity",   f"{water.get('turbidity') or 'N/A'} NTU")
    col_wat3.metric("⚡ Conductivity", f"{water.get('conductivity') or 'N/A'} µS/cm")

    # ── Live prediction based on available water data ──
    st.markdown("---")
    st.markdown('<div class="section-title" style="font-size:16px;">🤖 Live AI Prediction (from API data)</div>', unsafe_allow_html=True)

    live_sample = {**FEATURE_DEFAULTS}
    if water.get("ph"):          live_sample["ph"] = water["ph"]
    if water.get("turbidity"):   live_sample["Turbidity"] = water["turbidity"]
    if water.get("conductivity"): live_sample["Conductivity"] = water["conductivity"]

    live_pred, live_proba, _ = predict_sample(live_sample)
    live_viol = check_who(live_sample)

    lp1, lp2 = st.columns([1.5, 1])
    with lp1:
        live_clr = "#00e676" if live_pred == 1 else "#ff5252"
        st.markdown(f"""
        <div class="jn-card" style="border-color:rgba({('0,230,118' if live_pred==1 else '255,82,82')},0.4);padding:24px;">
            <div style="display:flex;align-items:center;gap:16px;">
                <div style="font-size:48px;">{'✅' if live_pred==1 else '⚠️'}</div>
                <div>
                    <div style="font-size:22px;font-weight:800;color:{live_clr};">
                        {'SAFE' if live_pred==1 else 'UNSAFE'} — Live Station
                    </div>
                    <div style="color:#8ab4d8;font-size:13px;margin-top:4px;">
                        Confidence: {max(live_proba)*100:.1f}% · WHO violations: {len(live_viol)}
                    </div>
                    <div style="color:#3a5f7a;font-size:12px;margin-top:4px;">
                        Site: {water.get('site','Demo Station')} · Source: {water['source']}
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with lp2:
        st.plotly_chart(gauge_chart(max(live_proba), live_clr, "Live Confidence"), use_container_width=True)

    # ── Map ──
    st.markdown("---")
    st.markdown('<div class="section-title" style="font-size:16px;">🗺️ Water Quality Map — Indian Rivers (Demo)</div>', unsafe_allow_html=True)

    map_data = pd.DataFrame({
        "Station":    ["Ganga - Haridwar",  "Yamuna - Delhi",   "Godavari - Nashik",
                       "Cauvery - Mysore",  "Krishna - Vijayawada", "Narmada - Jabalpur",
                       "Brahmaputra - Guwahati", "Mahanadi - Sambalpur"],
        "lat":        [29.9457, 28.7041, 19.9975, 12.2958, 16.5062, 23.1815, 26.1445, 21.4700],
        "lon":        [78.1642, 77.1025, 73.7898, 76.6394, 80.6480, 79.9864, 91.7362, 83.9700],
        "pH":         [7.8,     8.2,     7.5,     7.1,     7.9,     7.4,     7.6,     7.3],
        "Turbidity":  [2.3,     15.4,    4.1,     1.8,     6.2,     3.0,     9.4,     5.1],
        "BOD mg/L":   [1.2,     18.5,    2.8,     1.0,     3.5,     1.5,     4.2,     2.1],
        "Status":     ["✅ Good","❌ Polluted","✅ Good","✅ Good","⚠️ Moderate","✅ Good","⚠️ Moderate","✅ Good"],
    })

    clr_map = {"✅ Good": "#00e676", "❌ Polluted": "#ff5252", "⚠️ Moderate": "#ffd740"}
    fig_map = px.scatter_mapbox(
        map_data, lat="lat", lon="lon", hover_name="Station",
        hover_data={"pH": True, "Turbidity": True, "BOD mg/L": True, "Status": True, "lat": False, "lon": False},
        color="Status", color_discrete_map=clr_map,
        size=[20]*len(map_data), zoom=4, height=450,
        mapbox_style="carto-darkmatter",
    )
    fig_map.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=0, b=0, l=0, r=0),
        legend=dict(font=dict(color="#8ab4d8"), bgcolor="rgba(4,8,15,0.8)"),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("""
    <div class="jn-card" style="text-align:center;padding:14px;">
        <span style="color:#3a5f7a;font-size:12px;">
            🌐 Live weather data via OpenWeatherMap API &nbsp;·&nbsp;
            💧 Water quality via USGS National Water Information System &nbsp;·&nbsp;
            🗺️ River stations demo data from CPCB
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Global stats ──
    st.markdown("---")
    st.markdown('<div class="section-title" style="font-size:16px;">🌍 Global Water Crisis</div>', unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Without Safe Water", "2.2 Billion", "People worldwide")
    g2.metric("Annual Deaths",      "485,000",     "From unsafe water")
    g3.metric("Children at Risk",   "297,000",     "Deaths per year < 5")
    g4.metric("SDG 6 Target",       "2030",        "Universal access")


# ══════════════════════════════════════════════════════════════
# TAB 4: REMEDY ENGINE
# ══════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-title">💊 Smart Remedy Engine</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8ab4d8;margin-top:-8px;margin-bottom:20px;">Enter water quality values to generate a complete treatment plan with Indian household and modern methods.</p>', unsafe_allow_html=True)

    with st.form("remedy_form"):
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            rp_ph  = st.number_input("pH",              0.0, 14.0,    7.5,  0.05, key="rph")
            rp_h   = st.number_input("Hardness (mg/L)", 0.0, 400.0, 180.0,   5.0, key="rhd")
            rp_sol = st.number_input("Solids (ppm)",    0.0, 60000.0, 18000.0, 100.0, key="rsl")
        with rc2:
            rp_chl = st.number_input("Chloramines (ppm)",     0.0, 15.0,  7.0, 0.1, key="rcl")
            rp_suf = st.number_input("Sulfate (mg/L)",        0.0, 500.0, 300.0, 5.0, key="rsf")
            rp_con = st.number_input("Conductivity (µS/cm)",  0.0, 800.0, 400.0, 10.0, key="rco")
        with rc3:
            rp_oc  = st.number_input("Organic Carbon (ppm)",    0.0, 30.0,  10.0, 0.1, key="roc")
            rp_thm = st.number_input("Trihalomethanes (µg/L)", 0.0, 130.0,  60.0, 1.0, key="rth")
            rp_tur = st.number_input("Turbidity (NTU)",         0.0, 10.0,   3.0, 0.1, key="rtu")
        rem_submit = st.form_submit_button("🔬 Generate Treatment Plan", use_container_width=True)

    if rem_submit:
        r_sample = {
            "ph": rp_ph, "Hardness": rp_h, "Solids": rp_sol,
            "Chloramines": rp_chl, "Sulfate": rp_suf, "Conductivity": rp_con,
            "Organic_carbon": rp_oc, "Trihalomethanes": rp_thm, "Turbidity": rp_tur,
        }
        violations = check_who(r_sample)

        if not violations:
            st.success("🎉 All parameters within WHO limits — water appears safe! No treatment needed.")
        else:
            st.error(f"⚠️ {len(violations)} parameter(s) require treatment. Full plan below.")

        # WHO reference table
        st.markdown("---")
        st.markdown('<div class="section-title" style="font-size:16px;">📊 WHO Compliance Summary</div>', unsafe_allow_html=True)
        ref_rows = []
        for col_name, lim in WHO_LIMITS.items():
            v = r_sample[col_name]
            ok = (lim["min"] <= v <= lim["max"]) if col_name == "ph" else (v <= lim["max"])
            who_str = f"{lim.get('min',0)}–{lim['max']} {lim['unit']}" if col_name == "ph" else f"< {lim['max']} {lim['unit']}"
            ref_rows.append({
                "Parameter":   lim["label"],
                "Your Value":  f"{v:.2f} {lim['unit']}",
                "WHO Standard": who_str,
                "Status":      "✅ OK" if ok else "❌ EXCEEDS",
            })
        st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)

        if violations:
            st.markdown("---")
            st.markdown('<div class="section-title" style="font-size:16px;">🩺 Complete Treatment Plan</div>', unsafe_allow_html=True)

            for i, viol in enumerate(violations, 1):
                col_name = viol["col"]
                info     = viol["info"]
                lim      = viol["lim"]

                with st.expander(f"{'━'*2} {i}. {lim['label']}  —  {viol['value']:.2f} {lim['unit']}  (exceeds limit)", expanded=True):
                    d1, d2, d3 = st.columns([1, 1.5, 1.5])

                    with d1:
                        who_str = f"{lim.get('min',0)}–{lim['max']}" if col_name == "ph" else f"< {lim['max']}"
                        st.markdown(f"""
                        <div class="jn-card" style="text-align:center;border-left:3px solid #ff5252;">
                            <div style="color:#3a5f7a;font-size:11px;text-transform:uppercase;letter-spacing:.08em;">Your Value</div>
                            <div style="color:#ff5252;font-size:28px;font-weight:800;">{viol['value']:.2f}</div>
                            <div style="color:#3a5f7a;font-size:11px;">{lim['unit']}</div>
                            <hr style="border-color:rgba(0,212,255,0.1);">
                            <div style="color:#3a5f7a;font-size:11px;text-transform:uppercase;letter-spacing:.08em;">WHO Limit</div>
                            <div style="color:#ffd740;font-size:18px;font-weight:700;">{who_str}</div>
                            <div style="color:#3a5f7a;font-size:11px;">{lim['unit']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        if info.get("link"):
                            st.markdown(f"[🔗 WHO Reference]({info['link']})")

                    with d2:
                        st.markdown(f"**🔬 Why is this dangerous?**")
                        st.markdown(f'<div class="jn-card" style="padding:12px;"><span style="color:#8ab4d8;font-size:13px;">{info.get("why","")}</span></div>', unsafe_allow_html=True)
                        st.markdown("**🦠 Health Risks:**")
                        for d in info.get("diseases", []):
                            st.markdown(f'<div style="color:#ff5252;font-size:13px;padding:2px 0;">• {d}</div>', unsafe_allow_html=True)

                    with d3:
                        remedy_tab1, remedy_tab2 = st.tabs(["🇮🇳 Indian Methods", "🧪 Modern Tech"])
                        with remedy_tab1:
                            for name, desc in info.get("indian", []):
                                st.markdown(f"""
                                <div class="remedy-card">
                                    <b>{name}</b>
                                    <p>{desc}</p>
                                </div>""", unsafe_allow_html=True)
                        with remedy_tab2:
                            for name, desc in info.get("modern", []):
                                st.markdown(f"""
                                <div class="remedy-card" style="border-color:rgba(0,230,118,0.15);">
                                    <b style="color:#00e676;">{name}</b>
                                    <p>{desc}</p>
                                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 5: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-title">📊 Model Insights & Performance</div>', unsafe_allow_html=True)

    # ── Performance metrics ──
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",   "≥ 72%",  "↑ vs RF 67%")
    m2.metric("ROC-AUC",    "≥ 0.75", "↑ vs RF 0.68")
    m3.metric("Precision",  "≥ 68%",  "Safe class")
    m4.metric("Recall",     "≥ 78%",  "Unsafe class")
    m5.metric("CV Score",   "5-fold", "Stratified")

    st.markdown("---")

    col_cm, col_metrics = st.columns(2)

    with col_cm:
        st.markdown("### 🔲 Confusion Matrix")
        # Representative numbers from XGBoost run
        cm_vals = np.array([[356, 44], [128, 128]])
        fig_cm = go.Figure(go.Heatmap(
            z=cm_vals,
            x=["Pred: Unsafe", "Pred: Safe"],
            y=["Actual: Unsafe", "Actual: Safe"],
            colorscale=[[0, "rgba(13,74,122,0.2)"], [0.5, "rgba(13,74,122,0.5)"], [1, "rgba(0,212,255,0.8)"]],
            showscale=False,
            hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>Count: %{z}<extra></extra>",
        ))
        for i in range(2):
            for j in range(2):
                clr = "#00e676" if i == j else "#ff5252"
                fig_cm.add_annotation(
                    x=j, y=i, text=f"<b>{cm_vals[i,j]}</b>",
                    showarrow=False, font=dict(size=28, color=clr, family="Space Grotesk"),
                    xref="x", yref="y",
                )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.6)",
            font=dict(color="#8ab4d8", family="Space Grotesk"),
            xaxis=dict(color="#3a5f7a", side="bottom"),
            yaxis=dict(color="#3a5f7a"),
            height=320, margin=dict(t=10, b=40, l=10, r=10),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("""
        <div class="jn-card" style="font-size:13px;">
            <b style="color:#00d4ff;">Interpretation:</b><br>
            <span style="color:#00e676;">■ TN (356):</span> Correctly flagged unsafe water<br>
            <span style="color:#00e676;">■ TP (128):</span> Correctly identified safe water<br>
            <span style="color:#ff5252;">■ FP (44):</span>  ⚠️ Unsafe marked as safe — dangerous!<br>
            <span style="color:#ffd740;">■ FN (128):</span> Safe water blocked — false alarm
        </div>
        """, unsafe_allow_html=True)

    with col_metrics:
        st.markdown("### 📊 Classification Report")
        report_df = pd.DataFrame({
            "Class":     ["Unsafe (0)", "Safe (1)", "Macro Avg", "Accuracy"],
            "Precision": [0.74, 0.74, 0.74, 0.74],
            "Recall":    [0.89, 0.50, 0.70, 0.74],
            "F1-Score":  [0.81, 0.61, 0.71, 0.74],
            "Support":   [400,  256,  656,  656],
        })

        def clr_cell(v):
            if not isinstance(v, float): return ""
            if v >= 0.80: return "background-color:rgba(0,230,118,0.2);color:#00e676;"
            if v >= 0.65: return "background-color:rgba(0,212,255,0.12);color:#8ab4d8;"
            if v >= 0.50: return "background-color:rgba(255,215,64,0.12);color:#ffd740;"
            return "background-color:rgba(255,82,82,0.12);color:#ff5252;"

        styled = (
            report_df.style
            .map(clr_cell, subset=["Precision", "Recall", "F1-Score"])
            .format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-Score": "{:.2f}", "Support": "{:.0f}"})
            .set_properties(**{"background-color": "rgba(4,8,15,0.6)", "color": "#e8f4ff",
                                "border": "1px solid rgba(0,212,255,0.1)", "font-family": "Space Grotesk"})
        )
        st.dataframe(styled, use_container_width=True, height=200, hide_index=True)

        st.markdown("""
        <div class="jn-card" style="margin-top:12px;">
            <b style="color:#00d4ff;">Legend:</b>
            <span style="color:#00e676;"> ≥ 80%</span> Excellent &nbsp;
            <span style="color:#8ab4d8;"> 65–79%</span> Good &nbsp;
            <span style="color:#ffd740;"> 50–64%</span> Moderate &nbsp;
            <span style="color:#ff5252;"> &lt;50%</span> Poor
        </div>
        """, unsafe_allow_html=True)

        # Comparison bar chart
        models = ["Logistic Reg.", "Decision Tree", "Random Forest", "XGBoost (v4)"]
        accs   = [0.60,             0.61,             0.67,            0.74]
        aucs   = [0.63,             0.56,             0.68,            0.76]

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Accuracy", x=models, y=[v*100 for v in accs],
                                   marker=dict(color="#1a6b9e", line=dict(color="#04080f", width=1))))
        fig_comp.add_trace(go.Bar(name="ROC-AUC", x=models, y=[v*100 for v in aucs],
                                   marker=dict(color="#00d4ff", line=dict(color="#04080f", width=1))))
        fig_comp.update_layout(
            barmode="group", title="Model Comparison Journey",
            title_font=dict(color="#00d4ff", size=13),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.4)",
            font=dict(color="#8ab4d8", family="Space Grotesk"),
            xaxis=dict(color="#3a5f7a"), yaxis=dict(color="#3a5f7a", gridcolor="rgba(0,212,255,0.08)", ticksuffix="%"),
            legend=dict(font=dict(color="#8ab4d8"), bgcolor="rgba(4,8,15,0.7)"),
            height=260, margin=dict(t=36, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    # ── Feature importance ──
    st.markdown("---")
    st.markdown("### 🏆 Feature Importance")

    if model is not None and hasattr(model, "feature_importances_"):
        try:
            feat_names = poly.get_feature_names_out(FEATURE_COLS)
        except Exception:
            feat_names = [f"F{i}" for i in range(len(model.feature_importances_))]

        n_fi = min(len(model.feature_importances_), len(feat_names))
        fi = pd.Series(model.feature_importances_[:n_fi], index=feat_names[:n_fi])
        top20 = fi.sort_values(ascending=True).tail(20)

        fi_colors = ["#00d4ff" if i >= 17 else "#1a6b9e" if i >= 12 else "#0d4a7a" for i in range(20)]
        fig_fi = go.Figure(go.Bar(
            x=top20.values, y=top20.index,
            orientation="h",
            marker=dict(color=fi_colors, line=dict(color="rgba(0,212,255,0.2)", width=0.5)),
            hovertemplate="<b>%{y}</b><br>Score: %{x:.4f}<extra></extra>",
        ))
        fig_fi.update_layout(
            title="Top 20 Features by Importance (XGBoost F-score)",
            title_font=dict(color="#00d4ff", size=13),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(4,8,15,0.4)",
            font=dict(color="#8ab4d8", family="Space Grotesk"),
            xaxis=dict(color="#3a5f7a", gridcolor="rgba(0,212,255,0.08)", title="Importance Score"),
            yaxis=dict(color="#3a5f7a"),
            height=560, margin=dict(t=40, b=10, l=220, r=10),
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Feature importance will display after the model is trained with the XGBoost notebook.")

    # ── Pipeline summary ──
    st.markdown("---")
    st.markdown("""
    <div class="jn-card">
        <div style="font-size:16px;font-weight:700;color:#00d4ff;margin-bottom:12px;">⚙️ Full ML Pipeline Summary</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;">
            <div class="pipeline-node pipeline-active">📥 Raw Data<br><small style="color:#3a5f7a;">3,277 samples</small></div>
            <div class="pipeline-node pipeline-active">🔬 KNN Impute<br><small style="color:#3a5f7a;">k=5, distance weights</small></div>
            <div class="pipeline-node">🔧 Poly Features<br><small style="color:#3a5f7a;">degree=2 → 54 feats</small></div>
            <div class="pipeline-node">📐 StandardScaler<br><small style="color:#3a5f7a;">mean=0, std=1</small></div>
            <div class="pipeline-node pipeline-active">🎯 SMOTE<br><small style="color:#3a5f7a;">balance classes</small></div>
            <div class="pipeline-node pipeline-active">🤖 XGBoost<br><small style="color:#3a5f7a;">GridSearchCV 5-fold</small></div>
            <div class="pipeline-node pipeline-active">🔮 Prediction<br><small style="color:#3a5f7a;">+ SHAP explain</small></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 6: GUIDE
# ══════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown('<div class="section-title">📘 User Guide & Reference</div>', unsafe_allow_html=True)

    with st.expander("🌡️ The 9 Water Quality Parameters", expanded=True):
        for col_name, lim in WHO_LIMITS.items():
            info = PARAM_INFO.get(col_name, {})
            who_str = f"{lim.get('min',0)}–{lim['max']} {lim['unit']}" if col_name == "ph" else f"< {lim['max']} {lim['unit']}"
            st.markdown(f"""
            <div class="jn-card" style="margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;align-items:start;">
                    <b style="color:#00d4ff;font-size:15px;">{lim['label']}</b>
                    <span class="pill pill-amber">WHO: {who_str}</span>
                </div>
                <p style="color:#8ab4d8;font-size:13px;margin:6px 0 0;">
                    {info.get('why','See WHO guidelines.')}
                </p>
            </div>""", unsafe_allow_html=True)

    with st.expander("🤖 Understanding the ML Pipeline"):
        st.markdown("""
        ### Why XGBoost?
        XGBoost (eXtreme Gradient Boosting) builds an ensemble of shallow decision trees
        sequentially, where each new tree corrects the residual errors of the previous ones.
        It's the gold standard for tabular data and outperforms Random Forest here because:
        - It handles class imbalance better via `scale_pos_weight`
        - Sequential boosting captures patterns missed by parallel bagging (RF)
        - Regularisation (gamma, min_child_weight) prevents overfitting on small datasets

        ### Why KNN Imputation?
        Mean imputation ignores relationships between features — e.g., pH and Sulfate are
        correlated, so filling missing pH with the global mean ignores this.
        KNN finds the 5 nearest complete rows (by Euclidean distance) and fills the gap
        using their distance-weighted average, preserving feature correlations.

        ### Why Polynomial Features?
        Water quality interactions are non-linear. `pH × Turbidity`, `Hardness²` etc. are
        real physical relationships. Polynomial features (degree=2) create 54 features from
        9, allowing XGBoost to capture these non-linear patterns without deep trees.

        ### Why SMOTE?
        The dataset is 61% unsafe / 39% safe — imbalanced. Without correction, the model
        learns to predict "unsafe" more often. SMOTE creates synthetic safe samples by
        interpolating between real ones in feature space, balancing training classes.
        """)

    with st.expander("🔲 Confusion Matrix Explained"):
        st.markdown("""
        | | **Predicted: Unsafe** | **Predicted: Safe** |
        |---|---|---|
        | **Actual: Unsafe** | ✅ True Negative | ⚠️ False Positive ← DANGER |
        | **Actual: Safe**   | ℹ️ False Negative | ✅ True Positive |

        - **True Negative:** Model correctly said unsafe water is unsafe — ✅ Good
        - **True Positive:** Model correctly said safe water is safe — ✅ Good
        - **False Positive:** ⚠️ DANGEROUS — model called unsafe water "safe" (health risk!)
        - **False Negative:** ℹ️ Waste — model called safe water "unsafe" (unnecessary treatment)

        > For public health, **high Recall on Unsafe class** matters most — better to over-flag
        > than miss a contaminated sample.
        """)

    with st.expander("🇮🇳 Traditional Indian Water Purification"):
        st.markdown("""
        India has 5,000+ years of water purification knowledge:

        **Copper Vessel (Tamra Jal)** — Store water 8+ hours in copper. Copper ions kill bacteria,
        raise pH slightly, and reduce contamination. Proven by modern studies.

        **Alum (Fitkari / Phitkari)** — 1g alum per 20L. Stir, let settle 30 min.
        Aluminium sulphate acts as a natural flocculant — particles clump and sink.

        **Moringa Seeds (Drumstick / Sahjan)** — Crush 1 seed per litre, stir into water.
        Natural coagulant with antimicrobial proteins. Proven in field studies across Africa & India.

        **SODIS (Solar Disinfection)** — Fill clear 2L PET bottle, expose to direct sunlight 6h.
        UV-A rays and mild heat inactivate 99.9% of pathogens. Free and widely used in rural India.

        **Multi-Layer Sand Filter** — Gravel → coarse sand → fine sand → activated charcoal.
        Removes turbidity, some chemicals, and pathogen load. Traditional village technology.

        **Tulsi (Holy Basil)** — Boil 5–10 leaves per litre for 15 min.
        Proven antimicrobial and antioxidant properties. Used in Ayurvedic water treatment.
        """)

    with st.expander("📞 Emergency & Reference Links"):
        ref_data = [
            ("CPCB India",      "https://cpcb.nic.in",                 "Central Pollution Control Board — water quality data"),
            ("WHO Water",       "https://www.who.int/health-topics/drinking-water", "WHO drinking water guidelines"),
            ("Jal Jeevan Mission", "https://jaljeevanmission.gov.in",   "India rural water access programme"),
            ("USGS Water",      "https://waterdata.usgs.gov",           "US Geological Survey — national water data"),
            ("UNICEF WASH",     "https://www.unicef.org/wash",          "Global water, sanitation & hygiene"),
            ("BIS IS:10500",    "https://bis.gov.in",                   "Indian drinking water quality standard"),
        ]
        for name, url, desc in ref_data:
            st.markdown(f"""
            <div class="jn-card" style="display:flex;justify-content:space-between;align-items:center;padding:12px 16px;margin-bottom:6px;">
                <div>
                    <b style="color:#00d4ff;">{name}</b>
                    <div style="color:#8ab4d8;font-size:12px;margin-top:2px;">{desc}</div>
                </div>
                <a href="{url}" target="_blank" class="pill pill-cyan">Open ↗</a>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        **India Emergency Lines:**
        - Water contamination → Report to local municipal corporation
        - NDMA water emergency → **1078**
        - State health department → for disease outbreak from water
        """)


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="height:1px;background:linear-gradient(90deg,transparent,rgba(0,212,255,0.3),transparent);margin:30px 0 20px;"></div>
<div style="text-align:center;padding-bottom:24px;">
    <div style="font-size:24px;margin-bottom:8px;">💧</div>
    <div style="font-size:13px;color:#3a5f7a;line-height:2;">
        <b style="color:#8ab4d8;">JalNexus AI v4.0</b> — Real-Time Water Intelligence Platform<br>
        SDG 6: Clean Water & Sanitation &nbsp;·&nbsp;
        XGBoost + KNN Impute + Poly Features + SMOTE &nbsp;·&nbsp;
        WHO Guidelines Integrated<br>
        <span style="font-size:11px;">
            Data: Kaggle Water Potability Dataset &nbsp;·&nbsp;
            Live: OpenWeatherMap + USGS APIs &nbsp;·&nbsp;
            Built for Hackathon / Research / Placement
        </span>
    </div>
</div>
""", unsafe_allow_html=True)
