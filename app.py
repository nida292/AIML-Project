"""
Streamlit Web Application — Network Intrusion Detection System
Neo-Tech Digital Forensics UI  |  MSc Cyber Security
"""

import json
from pathlib import Path
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import streamlit as st

# ── Project root on sys.path ──────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, METRICS_DIR, METADATA_SAVE_PATH, MODEL_SAVE_PATH
from src.predict import load_model, predict
from src.utils import map_to_binary

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="NIDS — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Syne:wght@600;700;800&display=swap');

/* ── Design Tokens ── */
:root {
  --bg:        #21162B;
  --surface:   #2A1E38;
  --card:      #2D2040;
  --border:    #3E2D54;
  --violet:    #8B5CF6;
  --violet2:   #A78BFA;
  --lime:      #C6F66A;
  --ivory:     #F5F0E8;
  --lavender:  #B9A9CC;
  --charcoal:  #1C1826;
  --coral:     #D96C72;
  --mint:      #91D6A5;
  --muted:     #8C7E9E;
  --warn:      #F4C542;
}

/* ── App Shell ── */
html, body, [data-testid="stApp"] {
    background-color: var(--bg) !important;
    color: var(--ivory) !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Scrollbars ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--charcoal); }
::-webkit-scrollbar-thumb { background: var(--violet); border-radius: 4px; }

/* ══════════════════════════════════════════════
   SIDEBAR STYLING
══════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: var(--charcoal) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
}

/* Brand header */
.sidebar-brand-box {
    background: linear-gradient(135deg, #7C3AED 0%, #4C1D95 100%);
    padding: 20px 18px 16px;
    margin: 0 0 16px 0;
    border-bottom: 1px solid var(--border);
}
.sidebar-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    color: var(--lime);
    text-transform: uppercase;
    display: block;
    margin-bottom: 5px;
}
.sidebar-title {
    font-family: 'Syne', sans-serif;
    font-size: 16px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.25;
    margin-bottom: 4px;
}
.sidebar-subtitle {
    font-size: 11px;
    color: var(--lavender);
    font-family: 'Space Grotesk', sans-serif;
}

/* Navigation radio styling - clean, tight, professional */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    padding: 0 6px !important;
    margin-bottom: 14px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 6px !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display: flex !important;
    align-items: center !important;
    background: rgba(42, 30, 56, 0.45) !important;
    border: 1px solid rgba(62, 45, 84, 0.6) !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    color: var(--lavender) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    cursor: pointer !important;
    transition: all 0.16s ease !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(139, 92, 246, 0.15) !important;
    border-color: rgba(139, 92, 246, 0.45) !important;
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(139, 92, 246, 0.28) 0%, rgba(42, 30, 56, 0.85) 100%) !important;
    border: 1px solid var(--violet) !important;
    border-left: 4px solid var(--lime) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25) !important;
}

/* Sidebar metadata box */
.sidebar-status-box {
    background: rgba(33, 22, 43, 0.85);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin: 8px 6px 14px;
    font-family: 'JetBrains Mono', monospace;
}
.sidebar-status-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(62, 45, 84, 0.6);
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    font-weight: 700;
    color: var(--lime);
    letter-spacing: 1px;
}
.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--lime);
    box-shadow: 0 0 6px var(--lime);
}
.status-row {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    line-height: 1.8;
}
.status-label { color: var(--muted); }
.status-val   { color: var(--ivory); font-weight: 600; }

/* ══════════════════════════════════════════════
   MAIN CONTENT LAYOUT
══════════════════════════════════════════════ */
.block-container {
    padding: 2rem 2.8rem !important;
    max-width: 1400px !important;
}

/* Typography */
.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--lime);
    display: block;
    margin-bottom: 8px;
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(26px, 3.5vw, 42px);
    font-weight: 800;
    color: var(--ivory);
    line-height: 1.15;
    margin: 0 0 10px 0;
}
.page-title em {
    color: var(--violet2);
    font-style: normal;
}
.page-sub {
    font-size: 14.5px;
    color: var(--lavender);
    line-height: 1.65;
    max-width: 720px;
    margin: 0 0 1.8rem 0;
}
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--violet2);
    display: block;
    margin-bottom: 6px;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: var(--ivory);
    margin: 0 0 18px 0;
}

/* ══════════════════════════════════════════════
   CARDS & KPI GRIDS
══════════════════════════════════════════════ */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px;
    position: relative;
    overflow: hidden;
}
.card-top-line::before {
    content:'';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--violet), var(--lime));
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
    margin-bottom: 24px;
}
.kpi-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 24px;
}
@media (max-width: 1000px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .kpi-grid-4 { grid-template-columns: repeat(2, 1fr); }
}

.kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 16px 14px;
    position: relative;
    overflow: hidden;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.kpi:hover {
    transform: translateY(-2px);
    border-color: var(--violet);
}
.kpi::after {
    content:'';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent, var(--violet));
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    display: block;
    margin-bottom: 6px;
}
.kpi-value {
    font-family: 'Syne', sans-serif;
    font-size: 26px;
    font-weight: 800;
    line-height: 1.1;
    display: block;
    color: var(--accent, var(--lime));
    margin-bottom: 4px;
}
.kpi-sub {
    font-size: 11.5px;
    color: var(--muted);
}

/* ══════════════════════════════════════════════
   TABLES — CLEAN HTML (NO CODE BLOCKS)
══════════════════════════════════════════════ */
.tbl-wrap {
    width: 100%;
    overflow-x: auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 20px;
}
.tbl-wrap table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    white-space: nowrap;
}
.tbl-wrap th {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    padding: 12px 16px;
    text-align: left;
    border-bottom: 2px solid var(--border);
    background: var(--surface);
}
.tbl-wrap td {
    padding: 12px 16px;
    color: var(--ivory);
    border-bottom: 1px solid rgba(62, 45, 84, 0.45);
    vertical-align: middle;
}
.tbl-wrap tr:last-child td { border-bottom: none; }
.tbl-wrap tr:nth-child(even) td { background: rgba(255, 255, 255, 0.02); }
.tbl-wrap tr:hover td { background: rgba(139, 92, 246, 0.08); }
.tbl-wrap .best td {
    background: rgba(198, 246, 106, 0.07) !important;
}
.tbl-wrap .best td:first-child {
    color: var(--lime);
    font-weight: 700;
}
.best-badge {
    display: inline-block;
    background: rgba(198, 246, 106, 0.15);
    color: var(--lime);
    border: 1px solid rgba(198, 246, 106, 0.45);
    border-radius: 4px;
    padding: 1px 7px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    margin-left: 6px;
    vertical-align: middle;
}
.val-good  { color: var(--lime); font-family: 'JetBrains Mono', monospace; font-weight: 600; }
.val-ok    { color: var(--violet2); font-family: 'JetBrains Mono', monospace; font-weight: 500; }
.val-muted { color: var(--muted); font-family: 'JetBrains Mono', monospace; }

/* ══════════════════════════════════════════════
   SIDE-BY-SIDE TRAFFIC TABLES
══════════════════════════════════════════════ */
.traffic-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 24px;
}
@media (max-width: 900px) {
    .traffic-grid { grid-template-columns: 1fr; }
}

.traffic-box {
    background: var(--card);
    border-radius: 12px;
    border: 1px solid var(--border);
    overflow: hidden;
}
.traffic-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
}
.traffic-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.traffic-title {
    font-family: 'Syne', sans-serif;
    font-size: 14px;
    font-weight: 700;
    color: var(--ivory);
}
.traffic-box table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.traffic-box th {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    padding: 10px 16px;
    text-align: left;
    border-bottom: 1px solid var(--border);
}
.traffic-box td {
    padding: 10px 16px;
    border-bottom: 1px solid rgba(62, 45, 84, 0.4);
    vertical-align: top;
}
.traffic-box td:first-child { width: 40%; }
.traffic-box td:last-child  { width: 60%; color: var(--lavender); font-size: 12px; line-height: 1.5; }
.traffic-box tr:last-child td { border-bottom: none; }
.traffic-box tr:hover td { background: rgba(255, 255, 255, 0.03); }

.tag-attack {
    display: inline-block;
    background: rgba(217, 108, 114, 0.12);
    color: var(--coral);
    border: 1px solid rgba(217, 108, 114, 0.35);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    white-space: nowrap;
}
.tag-normal {
    display: inline-block;
    background: rgba(145, 214, 165, 0.12);
    color: var(--mint);
    border: 1px solid rgba(145, 214, 165, 0.35);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    white-space: nowrap;
}

/* ══════════════════════════════════════════════
   COMPONENTS & WIDGETS
══════════════════════════════════════════════ */
.feat-row {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding: 13px 0;
    border-bottom: 1px solid var(--border);
}
.feat-row:last-child { border-bottom: none; }
.feat-icon {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.28);
}
.feat-name { font-weight: 600; color: var(--ivory); font-size: 14px; }
.feat-desc { font-size: 12px; color: var(--muted); margin-top: 2px; line-height: 1.5; }

.step-item {
    display: flex;
    gap: 14px;
    padding: 13px 0;
    border-bottom: 1px solid var(--border);
    align-items: flex-start;
}
.step-item:last-child { border-bottom: none; }
.step-num {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    flex-shrink: 0;
    background: linear-gradient(135deg, var(--violet), #5B21B6);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 12px;
    color: #fff;
}
.step-text { font-size: 14px; color: var(--ivory); line-height: 1.6; }
.step-text span { color: var(--muted); font-size: 13px; }

/* Progress bar */
.prog-wrap {
    background: rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    height: 6px;
    overflow: hidden;
    margin: 5px 0 2px;
}
.prog-fill {
    height: 6px;
    border-radius: 4px;
    transition: width 0.3s ease;
}

/* Alert boxes */
.alert {
    border-radius: 10px;
    padding: 13px 18px;
    font-size: 14px;
    margin-bottom: 18px;
}
.alert-info    { background: rgba(139, 92, 246, 0.1); border: 1px solid rgba(139, 92, 246, 0.3); color: var(--lavender); }
.alert-success { background: rgba(145, 214, 165, 0.08); border: 1px solid rgba(145, 214, 165, 0.3); color: var(--mint); }
.alert-error   { background: rgba(217, 108, 114, 0.08); border: 1px solid rgba(217, 108, 114, 0.3); color: var(--coral); }
.alert strong  { font-weight: 700; color: #FFFFFF; }
.alert code    { font-family: 'JetBrains Mono', monospace; font-size: 12px; background: rgba(255, 255, 255, 0.1); padding: 2px 6px; border-radius: 4px; }

/* Image Panel */
.img-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 20px;
}
.img-panel-header {
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--surface);
}
.img-panel-dot { width: 7px; height: 7px; border-radius: 50%; }
.img-panel-label { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--lavender); }
.img-panel-body  { padding: 16px; }

/* Key-value rows */
.ds-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 0;
    border-bottom: 1px solid rgba(62, 45, 84, 0.5);
    font-size: 13px;
}
.ds-row:last-child { border-bottom: none; }
.ds-key { color: var(--muted); }
.ds-val { color: var(--ivory); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 12px; }

.tech-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid rgba(62, 45, 84, 0.4);
    font-size: 13px;
}
.tech-row:last-child { border-bottom: none; }
.tech-key { color: var(--muted); font-size: 11px; font-family: 'JetBrains Mono', monospace; letter-spacing: 1px; }
.tech-val { color: var(--ivory); font-weight: 500; }

/* Streamlit widget overrides */
.stButton > button {
    background: linear-gradient(135deg, #8B5CF6, #6D28D9) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 22px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.stDownloadButton > button {
    background: linear-gradient(135deg, #C6F66A, #A3E635) !important;
    color: #1C1826 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    padding: 10px 22px !important;
}
[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stMetric"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 16px !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 11px !important; }
[data-testid="stMetricValue"] { color: var(--violet2) !important; font-family: 'Syne', sans-serif !important; font-size: 28px !important; }
[data-testid="stExpander"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    # Sleek brand box
    st.markdown("""
    <div class="sidebar-brand-box">
      <span class="sidebar-badge">◈ NIDS PLATFORM</span>
      <div class="sidebar-title">Network Intrusion<br>Detection System</div>
      <div class="sidebar-subtitle">ML Cybersecurity Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation options mapped to internal page keys
    NAV_OPTIONS = [
        "◈  About the Project",
        "◉  Dataset Information",
        "◎  Upload & Predict",
        "📊  Model Performance",
        "🔑  Feature Importance",
    ]
    NAV_KEYS = ["About", "Dataset", "Predict", "Performance", "Features"]
    nav_map = dict(zip(NAV_OPTIONS, NAV_KEYS))

    # Radio-based navigation — clean single container, no gaps!
    selected_option = st.radio(
        "Navigation",
        NAV_OPTIONS,
        label_visibility="collapsed",
    )
    page = nav_map[selected_option]

    # Live system status box
    batch_info_html = ""
    if "latest_batch_metrics" in st.session_state and st.session_state["latest_batch_metrics"].get("has_ground_truth"):
        bm = st.session_state["latest_batch_metrics"]
        batch_info_html = (
            f'<div class="status-row"><span class="status-label">Batch Acc</span><span class="status-val" style="color:var(--lime);">{bm["accuracy"]*100:.1f}%</span></div>'
            f'<div class="status-row"><span class="status-label">Batch F1</span><span class="status-val" style="color:var(--lime);">{bm["macro_f1"]*100:.1f}%</span></div>'
        )

    st.markdown(f"""
    <div class="sidebar-status-box">
      <div class="sidebar-status-header">
        <span style="font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);">SYSTEM STATUS</span>
        <span class="status-pill"><span class="status-dot"></span>ACTIVE</span>
      </div>
      <div class="status-row"><span class="status-label">Model</span><span class="status-val">Decision Tree</span></div>
      <div class="status-row"><span class="status-label">Dataset</span><span class="status-val">RT-IoT2022</span></div>
      <div class="status-row"><span class="status-label">Records</span><span class="status-val">123,117</span></div>
      <div class="status-row"><span class="status-label">Accuracy</span><span class="status-val" style="color:var(--lime);">99.81%</span></div>
      <div class="status-row"><span class="status-label">Macro F1</span><span class="status-val" style="color:var(--lime);">96.79%</span></div>
      {batch_info_html}
      <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(62,45,84,0.5);font-size:9.5px;color:var(--muted);">
        MSc Cyber Security · 2026
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# DATA & MODEL HELPERS
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def cached_load_model():
    try:
        return load_model()
    except FileNotFoundError:
        return None, None

def load_metadata() -> dict:
    if METADATA_SAVE_PATH.exists():
        with open(METADATA_SAVE_PATH) as f:
            return json.load(f)
    return {}

def load_image(filename: str):
    p = FIGURES_DIR / filename
    return str(p) if p.exists() else None

@st.cache_data
def load_dataset_for_sampling():
    candidates = [
        PROJECT_ROOT / "RT_IoT2022.csv",
        PROJECT_ROOT / "data" / "RT_IoT2022.csv",
        PROJECT_ROOT / "sample_traffic_with_labels.csv",
        PROJECT_ROOT / "data" / "sample_traffic_with_labels.csv",
    ]
    for p in candidates:
        if p.exists():
            return pd.read_csv(p)
    return None

def generate_random_sample(sample_size: int = 35):
    df_full = load_dataset_for_sampling()
    if df_full is not None and len(df_full) > 0:
        # Truly random shuffled sample without fixed random seed
        sampled = df_full.sample(n=min(sample_size, len(df_full))).reset_index(drop=True)
    else:
        for p in [PROJECT_ROOT / "sample_traffic_with_labels.csv", PROJECT_ROOT / "sample_traffic.csv"]:
            if p.exists():
                fb = pd.read_csv(p)
                sampled = fb.sample(n=min(sample_size, len(fb)), replace=len(fb) < sample_size).reset_index(drop=True)
                break
        else:
            return None
    drop_cols = [c for c in ["Unnamed: 0"] if c in sampled.columns]
    return sampled.drop(columns=drop_cols)

def run_inference_pipeline(df: pd.DataFrame, pipeline, metadata: dict):
    """Run model inference and compute evaluation metrics if ground-truth exists."""
    gt_col = None
    for candidate in ["Attack_type", "attack_type", "Attack_Type", "label", "Label"]:
        if candidate in df.columns:
            gt_col = candidate
            break

    results = predict(df, pipeline, metadata)
    total = len(results)
    n_normal = (results["Traffic_Status"] == "Normal").sum()
    n_malicious = (results["Traffic_Status"] == "Malicious").sum()
    pct_mal = n_malicious / total * 100 if total else 0
    n_types = results["Predicted_Attack_Type"].nunique()

    metrics = None
    if gt_col:
        y_true = df[gt_col].astype(str)
        y_pred = results["Predicted_Attack_Type"].astype(str)

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        y_true_bin = map_to_binary(y_true)
        y_pred_bin = map_to_binary(y_pred)
        bin_acc = accuracy_score(y_true_bin, y_pred_bin)
        bin_f1 = f1_score(y_true_bin, y_pred_bin, pos_label="Malicious", zero_division=0)

        rep_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        rep_rows = []
        for k, v in rep_dict.items():
            if isinstance(v, dict):
                rep_rows.append({
                    "Category": k,
                    "Precision": f"{v['precision']*100:.1f}%",
                    "Recall": f"{v['recall']*100:.1f}%",
                    "F1-Score": f"{v['f1-score']*100:.1f}%",
                    "Support": int(v["support"])
                })
        rep_df = pd.DataFrame(rep_rows)

        unique_labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
        cm_matrix = confusion_matrix(y_true, y_pred, labels=unique_labels)

        metrics = {
            "has_ground_truth": True,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "binary_acc": bin_acc,
            "binary_f1": bin_f1,
            "report_df": rep_df,
            "confusion_matrix": cm_matrix,
            "labels": unique_labels,
            "y_true": y_true,
            "y_pred": y_pred,
            "gt_col": gt_col
        }

    return {
        "df": df,
        "results": results,
        "total": total,
        "n_normal": n_normal,
        "n_malicious": n_malicious,
        "pct_mal": pct_mal,
        "n_types": n_types,
        "has_gt": gt_col is not None,
        "metrics": metrics
    }

def img_panel(label: str, dot_color: str, path: str):
    panel_html = (
        f'<div class="img-panel">'
        f'<div class="img-panel-header">'
        f'<div class="img-panel-dot" style="background:{dot_color};"></div>'
        f'<span class="img-panel-label">{label}</span>'
        f'</div>'
        f'<div class="img-panel-body">'
    )
    st.markdown(panel_html, unsafe_allow_html=True)
    st.image(path, use_container_width=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

def build_html_table(df: pd.DataFrame, best_row_idx: int = -1,
                     pct_cols: list = None, time_col: str = None) -> str:
    """Build a complete, unindented HTML table in one pass to avoid Markdown code blocks."""
    pct_cols = pct_cols or []
    header_cells = "".join(f"<th>{c}</th>" for c in df.columns)
    thead = f"<thead><tr>{header_cells}</tr></thead>"

    body_rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        is_best = (i == best_row_idx)
        row_cls = ' class="best"' if is_best else ""
        cells = []
        for j, (col, val) in enumerate(zip(df.columns, row)):
            if col in pct_cols and isinstance(val, (int, float)):
                txt = f"{val*100:.2f}%"
                css = "val-good" if is_best else ("val-ok" if val >= 0.98 else "val-muted")
            elif col == time_col:
                txt = str(val)
                css = "val-muted"
            else:
                txt = str(val)
                css = ""
            if is_best and j == 0:
                txt += ' <span class="best-badge">★ BEST</span>'
            cell_tag = f'<td class="{css}">{txt}</td>' if css else f"<td>{txt}</td>"
            cells.append(cell_tag)
        body_rows.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    tbody = f"<tbody>{''.join(body_rows)}</tbody>"
    return f'<div class="tbl-wrap"><table>{thead}{tbody}</table></div>'


# ══════════════════════════════════════════════════════════════
# PAGE 1 — ABOUT THE PROJECT
# ══════════════════════════════════════════════════════════════
if page == "About":

    st.markdown("""
    <span class="eyebrow">◈ MSc Cyber Security · RT-IoT2022 · scikit-learn</span>
    <h1 class="page-title">Machine Learning-Based<br><em>Network Intrusion</em><br>Detection System</h1>
    <p class="page-sub">
        Automated, pattern-driven classification of IoT network traffic into
        normal categories and specific attack types — using supervised machine learning
        trained on 123,117 real-world network flow records.
    </p>
    """, unsafe_allow_html=True)

    # KPI stat grid
    st.markdown("""
    <div class="kpi-grid">
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Multi-Class Accuracy</span>
        <span class="kpi-value">99.81%</span>
        <span class="kpi-sub">Decision Tree</span>
      </div>
      <div class="kpi" style="--accent:#A78BFA">
        <span class="kpi-label">Macro F1-Score</span>
        <span class="kpi-value">96.79%</span>
        <span class="kpi-sub">12 classes</span>
      </div>
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Binary Accuracy</span>
        <span class="kpi-value">99.87%</span>
        <span class="kpi-sub">Normal vs Attack</span>
      </div>
      <div class="kpi" style="--accent:#A78BFA">
        <span class="kpi-label">Dataset Records</span>
        <span class="kpi-value">123K</span>
        <span class="kpi-sub">RT-IoT2022</span>
      </div>
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Traffic Classes</span>
        <span class="kpi-value">12</span>
        <span class="kpi-sub">3 Normal · 9 Attack</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        st.markdown('<div class="card card-top-line">', unsafe_allow_html=True)
        st.markdown('<span class="section-label">System Pipeline</span><div class="section-title">How It Works</div>', unsafe_allow_html=True)
        steps = [
            ("Network Features Captured",
             "Flow statistics, protocol flags, packet counts and timing are extracted from network captures."),
            ("ML Model Analyses Each Flow",
             "The <strong>Decision Tree classifier</strong> examines 83 features per record in milliseconds."),
            ("Multi-Class Classification",
             "Each record is assigned to one of <strong>12 categories</strong> — a specific attack type or normal IoT traffic."),
            ("Binary Threat Label",
             "A secondary <strong>Normal / Malicious</strong> verdict is derived for rapid security triage."),
        ]
        for i, (title, desc) in enumerate(steps, 1):
            st.markdown(
                f'<div class="step-item">'
                f'<div class="step-num">{i}</div>'
                f'<div class="step-text"><strong>{title}</strong><br><span>{desc}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="card card-top-line">', unsafe_allow_html=True)
        st.markdown('<span class="section-label">Platform Capabilities</span><div class="section-title">Key Features</div>', unsafe_allow_html=True)
        feats = [
            ("🔮", "Multi-Class Classification", "Identifies 9 specific attack types — not just a vague threat flag."),
            ("⚡", "Binary Threat Detection",     "Instant Normal vs Malicious verdict with 99.87% accuracy."),
            ("📂", "Batch CSV Prediction",        "Upload any network flow CSV for bulk analysis and instant export."),
            ("🧬", "Feature Explainability",      "Top-20 feature importance reveals what drives each classification."),
            ("📊", "Performance Metrics",         "Full classification report, confusion matrices, and comparison tables."),
        ]
        for icon, name, desc in feats:
            st.markdown(
                f'<div class="feat-row">'
                f'<div class="feat-icon">{icon}</div>'
                f'<div><div class="feat-name">{name}</div><div class="feat-desc">{desc}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Traffic taxonomy tables — side-by-side, perfectly formatted
    st.markdown('<span class="section-label">Traffic Taxonomy</span><div class="section-title">Detected Categories</div>', unsafe_allow_html=True)

    attacks = [
        ("DOS_SYN_Hping",          "SYN flood denial-of-service, generates massive half-open TCP connections"),
        ("ARP_poisioning",         "ARP cache poisoning / man-in-the-middle interception"),
        ("NMAP_UDP_SCAN",          "UDP port reconnaissance scan using Nmap probes"),
        ("NMAP_XMAS_TREE_SCAN",    "Stealth scan setting FIN, PSH and URG flags simultaneously"),
        ("NMAP_OS_DETECTION",      "OS fingerprinting and version detection via Nmap probes"),
        ("NMAP_TCP_scan",          "TCP SYN/connect port scan for open service discovery"),
        ("DDOS_Slowloris",         "HTTP slow-read DDoS — holds connections open to exhaust web server threads"),
        ("Metasploit_Brute_Force_SSH", "Automated SSH credential brute-force attack via Metasploit framework"),
        ("NMAP_FIN_SCAN",          "Stealth FIN-only scan to bypass stateless firewalls"),
    ]
    normals = [
        ("MQTT_Publish",  "IoT MQTT protocol publish messages from connected smart devices"),
        ("Thing_Speak",   "ThingSpeak cloud IoT data upload and telemetry traffic"),
        ("Wipro_bulb",    "Wipro smart bulb device local network telemetry and control"),
    ]

    def _format_traffic_rows(items: list, tag_cls: str) -> str:
        return "".join(
            f'<tr><td><span class="{tag_cls}">{name}</span></td><td>{desc}</td></tr>'
            for name, desc in items
        )

    attack_html = (
        f'<div class="traffic-box">'
        f'<div class="traffic-header">'
        f'<div class="traffic-dot" style="background:#D96C72;"></div>'
        f'<span class="traffic-title">Attack Traffic &nbsp;<span style="font-size:11px;color:#D96C72;font-family:\'JetBrains Mono\',monospace;">9 categories</span></span>'
        f'</div>'
        f'<table>'
        f'<thead><tr><th>Attack Type</th><th>Description</th></tr></thead>'
        f'<tbody>{_format_traffic_rows(attacks, "tag-attack")}</tbody>'
        f'</table>'
        f'</div>'
    )

    normal_html = (
        f'<div class="traffic-box">'
        f'<div class="traffic-header">'
        f'<div class="traffic-dot" style="background:#91D6A5;"></div>'
        f'<span class="traffic-title">Normal Traffic &nbsp;<span style="font-size:11px;color:#91D6A5;font-family:\'JetBrains Mono\',monospace;">3 categories</span></span>'
        f'</div>'
        f'<table>'
        f'<thead><tr><th>Traffic Type</th><th>Description</th></tr></thead>'
        f'<tbody>{_format_traffic_rows(normals, "tag-normal")}</tbody>'
        f'</table>'
        f'</div>'
    )

    st.markdown(f'<div class="traffic-grid">{attack_html}{normal_html}</div>', unsafe_allow_html=True)

    # Tech stack
    stack = [
        ("Language", "Python 3.12"),
        ("ML Library", "scikit-learn 1.9"),
        ("Data Handling", "pandas · numpy"),
        ("Visualisation", "matplotlib · seaborn"),
        ("Interface", "Streamlit 1.67"),
        ("Model Storage", "joblib pipeline"),
    ]
    stack_rows = "".join(
        f'<div class="tech-row"><span class="tech-key">{k}</span><span class="tech-val">{v}</span></div>'
        for k, v in stack
    )
    st.markdown(f"""
    <div class="card" style="margin-top:0;">
      <span class="section-label">Tech Stack</span>
      {stack_rows}
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 2 — DATASET INFORMATION
# ══════════════════════════════════════════════════════════════
elif page == "Dataset":

    st.markdown("""
    <span class="eyebrow">◈ UCI Machine Learning Repository</span>
    <h1 class="page-title">Dataset <em>Information</em></h1>
    <p class="page-sub">RT-IoT2022 — a real-world IoT network traffic dataset containing
    123,117 labelled flow records across 12 traffic categories captured in a controlled IoT environment.</p>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1.6], gap="large")

    with left:
        ds_data = [
            ("Total Records",        "123,117"),
            ("Total Columns",        "85"),
            ("Usable ML Features",   "83"),
            ("Numerical Features",   "81"),
            ("Categorical Features", "2  (proto, service)"),
            ("Target Column",        "Attack_type"),
            ("Unique Classes",       "12"),
            ("Missing Values",       "None ✓"),
            ("Duplicate Rows",       "None ✓"),
            ("Train Set",            "98,493  (80%)"),
            ("Test Set",             "24,624  (20%)"),
            ("Split Strategy",       "Stratified · seed=42"),
        ]
        rows_html = "".join(
            f'<div class="ds-row"><span class="ds-key">{k}</span><span class="ds-val">{v}</span></div>'
            for k, v in ds_data
        )
        st.markdown(
            f'<div class="card card-top-line">'
            f'<span class="section-label">Dataset Properties</span>'
            f'<div class="section-title">At a Glance</div>'
            f'{rows_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with right:
        # Class distribution with clean unindented HTML bars (fixes raw code block error!)
        classes = [
            ("DOS_SYN_Hping",             94659, "attack", 76.9),
            ("Thing_Speak",                8108, "normal",  6.6),
            ("ARP_poisioning",             7750, "attack",  6.3),
            ("MQTT_Publish",               4146, "normal",  3.4),
            ("NMAP_UDP_SCAN",              2590, "attack",  2.1),
            ("NMAP_XMAS_TREE_SCAN",        2010, "attack",  1.6),
            ("NMAP_OS_DETECTION",          2000, "attack",  1.6),
            ("NMAP_TCP_scan",              1002, "attack",  0.8),
            ("DDOS_Slowloris",              534, "attack",  0.4),
            ("Wipro_bulb",                  253, "normal",  0.2),
            ("Metasploit_Brute_Force_SSH",   37, "attack", 0.03),
            ("NMAP_FIN_SCAN",               28, "attack", 0.02),
        ]
        bars_items = []
        for name, count, typ, pct in classes:
            bar_pct = min(pct / 76.9 * 100, 100)
            color   = "#91D6A5" if typ == "normal" else "#D96C72"
            bar_html = (
                f'<div style="margin-bottom:12px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
                f'<span style="font-size:12px;font-family:\'JetBrains Mono\',monospace;color:var(--ivory);">{name}</span>'
                f'<span style="font-size:11px;color:{color};font-weight:700;font-family:\'JetBrains Mono\',monospace;">{pct:.1f}% · {count:,}</span>'
                f'</div>'
                f'<div class="prog-wrap"><div class="prog-fill" style="width:{bar_pct:.1f}%;background:{color};"></div></div>'
                f'</div>'
            )
            bars_items.append(bar_html)

        bars_content = "".join(bars_items)
        st.markdown(
            f'<div class="card card-top-line">'
            f'<span class="section-label">Class Breakdown</span>'
            f'<div class="section-title">Traffic Distribution</div>'
            f'{bars_content}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Exploratory Analysis</span><div class="section-title">Visualizations</div>', unsafe_allow_html=True)

    dist_img = load_image("class_distribution.png")
    bin_img  = load_image("binary_distribution.png")
    imb_img  = load_image("class_imbalance.png")
    corr_img = load_image("correlation_matrix.png")

    if dist_img or bin_img:
        v1, v2 = st.columns(2, gap="large")
        if dist_img:
            with v1: img_panel("class_distribution.png · Multi-Class Breakdown", "#8B5CF6", dist_img)
        if bin_img:
            with v2: img_panel("binary_distribution.png · Normal vs Malicious", "#C6F66A", bin_img)
    if imb_img or corr_img:
        v3, v4 = st.columns(2, gap="large")
        if imb_img:
            with v3: img_panel("class_imbalance.png · Ratio Imbalance", "#D96C72", imb_img)
        if corr_img:
            with v4: img_panel("correlation_matrix.png · Feature Correlation", "#B9A9CC", corr_img)


# ══════════════════════════════════════════════════════════════
# PAGE 3 — UPLOAD & PREDICT
# ══════════════════════════════════════════════════════════════
elif page == "Predict":

    st.markdown("""
    <span class="eyebrow">◈ Inference Engine · Decision Tree Classifier</span>
    <h1 class="page-title">Upload &amp; <em>Predict</em></h1>
    <p class="page-sub">Upload a network traffic CSV or draw a live random sample from RT-IoT2022
    to classify each flow into its attack or normal category instantly.</p>
    """, unsafe_allow_html=True)

    pipeline, metadata = cached_load_model()

    if pipeline is None:
        st.markdown(
            '<div class="alert alert-error">⚠️ <strong>No trained model found.</strong> Run <code>python src/train.py</code> first.</div>',
            unsafe_allow_html=True,
        )
    else:
        meta = load_metadata()
        model_name = meta.get("model_name", "Decision Tree")
        macro_f1   = meta.get("macro_f1", "0.9679")
        train_date = str(meta.get("training_date", "N/A"))[:10]
        st.markdown(
            f'<div class="alert alert-success">'
            f'✓ &nbsp;<strong>Model ready</strong> &nbsp;·&nbsp; '
            f'{model_name} &nbsp;·&nbsp; Macro F1: <strong>{macro_f1}</strong> &nbsp;·&nbsp; '
            f'Trained: <strong>{train_date}</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_upload, col_sample = st.columns(2, gap="large")

        with col_upload:
            st.markdown("""
            <div class="card card-top-line" style="height:100%;">
              <span class="section-label">Source Option 1</span>
              <div class="section-title" style="margin-bottom:8px;">Upload Network CSV</div>
              <div style="font-size:13px;color:var(--lavender);line-height:1.6;margin-bottom:12px;">
                Upload a custom network traffic flow CSV. Features will be validated and classified. If an <code>Attack_type</code> column is included, model performance metrics will be calculated automatically.
              </div>
            """, unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Drop a CSV file here, or click to browse",
                type=["csv"],
                key="uploaded_flow_file",
                help="Accepts CSV files with network flow features."
            )

            current_sig = f"{uploaded_file.name}_{uploaded_file.size}" if uploaded_file is not None else None
            # Auto-detect if file has changed or was removed
            if current_sig != st.session_state.get("last_uploaded_sig"):
                st.session_state["last_uploaded_sig"] = current_sig
                st.session_state["upload_data"] = None
                if st.session_state.get("active_source") == "upload":
                    st.session_state["active_source"] = None

            if uploaded_file is not None:
                try:
                    uploaded_raw = pd.read_csv(uploaded_file)
                    gt_present = any(
                        c in uploaded_raw.columns
                        for c in ["Attack_type", "attack_type", "Attack_Type", "label", "Label"]
                    )
                    gt_badge = '<span style="color:#C6F66A;font-weight:600;">✓ Ground-truth label found</span>' if gt_present else '<span style="color:var(--muted);">Features only (no labels)</span>'
                    st.markdown(
                        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:11.5px;color:var(--ivory);margin:8px 0 12px;background:rgba(33,22,43,0.6);padding:8px 12px;border-radius:6px;border:1px solid var(--border);">'
                        f'📄 <strong>{uploaded_file.name}</strong> &nbsp;·&nbsp; <span style="color:var(--lime);">{len(uploaded_raw):,} records</span> × {uploaded_raw.shape[1]} cols &nbsp;·&nbsp; {gt_badge}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    if st.button("⚡  Predict on Uploaded CSV", key="btn_run_uploaded", type="primary", use_container_width=True):
                        with st.spinner(f"Analyzing {len(uploaded_raw):,} uploaded records…"):
                            processed = run_inference_pipeline(uploaded_raw, pipeline, metadata)
                            processed["filename"] = uploaded_file.name
                            processed["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            st.session_state["upload_data"] = processed
                            st.session_state["active_source"] = "upload"

                            # Update session state for Model Performance page
                            if processed["has_gt"]:
                                st.session_state["latest_batch_metrics"] = {
                                    "source": f"Uploaded CSV: {uploaded_file.name}",
                                    "has_ground_truth": True,
                                    "accuracy": processed["metrics"]["accuracy"],
                                    "macro_f1": processed["metrics"]["macro_f1"],
                                    "weighted_f1": processed["metrics"]["weighted_f1"],
                                    "binary_acc": processed["metrics"]["binary_acc"],
                                    "binary_f1": processed["metrics"]["binary_f1"],
                                    "total_records": processed["total"],
                                    "timestamp": processed["timestamp"],
                                    "report_df": processed["metrics"]["report_df"],
                                    "confusion_matrix": processed["metrics"]["confusion_matrix"],
                                    "labels": processed["metrics"]["labels"]
                                }
                except Exception as e:
                    st.error(f"Error reading uploaded CSV: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

        with col_sample:
            st.markdown("""
            <div class="card card-top-line" style="height:100%;">
              <span class="section-label">Source Option 2</span>
              <div class="section-title" style="margin-bottom:8px;">Live RT-IoT2022 Sample</div>
              <div style="font-size:13px;color:var(--lavender);line-height:1.6;margin-bottom:12px;">
                Draw fresh random network flows from the RT-IoT2022 dataset. Every click shuffles and selects a new random set with dynamic distributions.
              </div>
            """, unsafe_allow_html=True)

            sample_size = st.selectbox(
                "Records to sample",
                options=[25, 35, 45, 60],
                index=1,
                key="sample_size_select",
                help="Select the number of records to randomly draw and shuffle from RT-IoT2022."
            )

            if st.button("🎲  Generate & Predict Random Sample", key="btn_run_sample", type="secondary", use_container_width=True):
                with st.spinner(f"Sampling {sample_size} random flows from RT-IoT2022…"):
                    new_sample = generate_random_sample(sample_size=sample_size)
                    if new_sample is not None and len(new_sample) > 0:
                        sample_count = st.session_state.get("sample_count", 0) + 1
                        st.session_state["sample_count"] = sample_count
                        processed = run_inference_pipeline(new_sample, pipeline, metadata)
                        processed["sample_id"] = sample_count
                        processed["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        st.session_state["sample_data"] = processed
                        st.session_state["active_source"] = "sample"

                        # Update session state for Model Performance page
                        if processed["has_gt"]:
                            st.session_state["latest_batch_metrics"] = {
                                "source": f"Generated Sample #{sample_count} ({sample_size} records)",
                                "has_ground_truth": True,
                                "accuracy": processed["metrics"]["accuracy"],
                                "macro_f1": processed["metrics"]["macro_f1"],
                                "weighted_f1": processed["metrics"]["weighted_f1"],
                                "binary_acc": processed["metrics"]["binary_acc"],
                                "binary_f1": processed["metrics"]["binary_f1"],
                                "total_records": processed["total"],
                                "timestamp": processed["timestamp"],
                                "report_df": processed["metrics"]["report_df"],
                                "confusion_matrix": processed["metrics"]["confusion_matrix"],
                                "labels": processed["metrics"]["labels"]
                            }
                    else:
                        st.error("Could not load dataset for sampling.")

            sample_cnt = st.session_state.get("sample_count", 0)
            if sample_cnt > 0 and st.session_state.get("sample_data") is not None:
                last_sample = st.session_state["sample_data"]
                st.markdown(
                    f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:11.5px;color:var(--lavender);margin-top:12px;background:rgba(33,22,43,0.6);padding:8px 12px;border-radius:6px;border:1px solid var(--border);">'
                    f'🎲 Current Generated Sample: <strong>Batch #{last_sample.get("sample_id", sample_cnt)}</strong> ({last_sample["total"]} flows shuffled)'
                    f'</div>',
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Resolve strictly isolated active data source ──
        active_source = st.session_state.get("active_source")
        active = None
        source_banner_html = ""

        if active_source == "upload" and st.session_state.get("upload_data") is not None:
            active = st.session_state["upload_data"]
            source_banner_html = f"""
            <div class="alert alert-info" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
              <div>
                <strong>Active Inference: Uploaded CSV</strong><br>
                <span style="font-size:12px;color:var(--lavender);">Filename: <strong>{active['filename']}</strong></span>
              </div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--lime);">
                {active['total']:,} records analysed &nbsp;·&nbsp; {active['df'].shape[1]} columns
              </div>
            </div>
            """

        elif active_source == "sample" and st.session_state.get("sample_data") is not None:
            active = st.session_state["sample_data"]
            source_banner_html = f"""
            <div class="alert alert-info" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
              <div>
                <strong>Active Inference: Generated Sample</strong><br>
                <span style="font-size:12px;color:var(--lavender);">Selection: <strong>Fresh Random Sample (Batch #{active['sample_id']} · Shuffled)</strong></span>
              </div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--lime);">
                {active['total']:,} records analysed &nbsp;·&nbsp; {active['df'].shape[1]} columns
              </div>
            </div>
            """

        if active is None:
            st.markdown("<br>", unsafe_allow_html=True)
            if uploaded_file is not None:
                st.markdown(
                    '<div class="alert alert-info">👆 File uploaded! Click <strong>"⚡ Predict on Uploaded CSV"</strong> above to run inference, or click <strong>"🎲 Generate &amp; Predict Random Sample"</strong> to test on a random sample.</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="alert alert-info">👆 Upload a CSV file on the left and click <strong>"⚡ Predict on Uploaded CSV"</strong>, or click <strong>"🎲 Generate &amp; Predict Random Sample"</strong> on the right to start.</div>',
                    unsafe_allow_html=True
                )

        else:
            try:
                results = active["results"]
                total = active["total"]
                n_normal = active["n_normal"]
                n_malicious = active["n_malicious"]
                pct_mal = active["pct_mal"]
                n_types = active["n_types"]
                input_df = active["df"]

                st.markdown("<hr>", unsafe_allow_html=True)
                st.markdown(source_banner_html, unsafe_allow_html=True)

                # Ground Truth Model Performance (Only if ground-truth labels exist!)
                if active["has_gt"] and active["metrics"] is not None:
                    m = active["metrics"]
                    acc = m["accuracy"]
                    macro_f1 = m["macro_f1"]
                    weighted_f1 = m["weighted_f1"]
                    bin_acc = m["binary_acc"]
                    bin_f1 = m["binary_f1"]
                    correct_count = int(round(acc * total))

                    st.markdown(
                        f'<span class="section-label" style="color:var(--lime);">Verified Evaluation · Ground Truth Comparison</span>'
                        f'<div class="section-title">Batch Model Performance (Live)</div>',
                        unsafe_allow_html=True
                    )
                    st.markdown(f"""
                    <div class="kpi-grid">
                      <div class="kpi" style="--accent:#C6F66A">
                        <span class="kpi-label">Batch Accuracy</span>
                        <span class="kpi-value">{acc*100:.2f}%</span>
                        <span class="kpi-sub">{correct_count} / {total} correct</span>
                      </div>
                      <div class="kpi" style="--accent:#A78BFA">
                        <span class="kpi-label">Batch Macro F1</span>
                        <span class="kpi-value">{macro_f1*100:.2f}%</span>
                        <span class="kpi-sub">unweighted average</span>
                      </div>
                      <div class="kpi" style="--accent:#C6F66A">
                        <span class="kpi-label">Binary Accuracy</span>
                        <span class="kpi-value">{bin_acc*100:.2f}%</span>
                        <span class="kpi-sub">Normal vs Malicious</span>
                      </div>
                      <div class="kpi" style="--accent:#A78BFA">
                        <span class="kpi-label">Binary F1</span>
                        <span class="kpi-value">{bin_f1*100:.2f}%</span>
                        <span class="kpi-sub">malicious detection</span>
                      </div>
                      <div class="kpi" style="--accent:#91D6A5">
                        <span class="kpi-label">Weighted F1</span>
                        <span class="kpi-value">{weighted_f1*100:.2f}%</span>
                        <span class="kpi-sub">class-weighted</span>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    with st.expander("📊  View Batch Confusion Matrix & Classification Report"):
                        cm_col1, cm_col2 = st.columns([1, 1], gap="medium")
                        with cm_col1:
                            st.markdown('<span class="section-label">Batch Confusion Matrix</span>', unsafe_allow_html=True)
                            fig, ax = plt.subplots(figsize=(6, 5))
                            fig.patch.set_facecolor('#2A1E38')
                            ax.set_facecolor('#2A1E38')
                            sns.heatmap(
                                m["confusion_matrix"], annot=True, fmt='d', cmap='Purples',
                                xticklabels=m["labels"], yticklabels=m["labels"],
                                ax=ax, cbar=False, annot_kws={"size": 9}
                            )
                            ax.tick_params(colors='#F5F0E8', labelsize=8)
                            plt.xticks(rotation=45, ha='right', color='#F5F0E8')
                            plt.yticks(rotation=0, color='#F5F0E8')
                            ax.set_xlabel('Predicted Label', color='#F5F0E8', fontsize=9)
                            ax.set_ylabel('True Label', color='#F5F0E8', fontsize=9)
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)
                        with cm_col2:
                            st.markdown('<span class="section-label">Per-Class Report</span>', unsafe_allow_html=True)
                            st.dataframe(m["report_df"], use_container_width=True)

                else:
                    st.markdown(
                        f'<div class="alert alert-info">ℹ️ <strong>Unlabeled Data:</strong> The active dataset does not include an <code>Attack_type</code> ground truth column. Traffic classifications and summary distributions are displayed below. To benchmark accuracy on your own dataset, include the <code>Attack_type</code> column.</div>',
                        unsafe_allow_html=True
                    )

                st.markdown('<span class="section-label">Inference Results</span><div class="section-title">Prediction Summary</div>', unsafe_allow_html=True)

                st.markdown(f"""
                <div class="kpi-grid-4">
                  <div class="kpi" style="--accent:#A78BFA">
                    <span class="kpi-label">Total Records</span>
                    <span class="kpi-value">{total:,}</span>
                    <span class="kpi-sub">flows analysed</span>
                  </div>
                  <div class="kpi" style="--accent:#91D6A5">
                    <span class="kpi-label">Normal</span>
                    <span class="kpi-value" style="color:#91D6A5">{n_normal:,}</span>
                    <span class="kpi-sub">{100-pct_mal:.1f}% of traffic</span>
                  </div>
                  <div class="kpi" style="--accent:#D96C72">
                    <span class="kpi-label">Malicious</span>
                    <span class="kpi-value" style="color:#D96C72">{n_malicious:,}</span>
                    <span class="kpi-sub">{pct_mal:.1f}% of traffic</span>
                  </div>
                  <div class="kpi" style="--accent:#F4C542">
                    <span class="kpi-label">Attack Types</span>
                    <span class="kpi-value" style="color:#F4C542">{n_types}</span>
                    <span class="kpi-sub">unique categories</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                chart_l, chart_r = st.columns(2, gap="large")
                with chart_l:
                    st.markdown('<span class="section-label">Traffic Status</span>', unsafe_allow_html=True)
                    st.bar_chart(results["Traffic_Status"].value_counts())
                with chart_r:
                    st.markdown('<span class="section-label">Attack Type Breakdown</span>', unsafe_allow_html=True)
                    st.bar_chart(results["Predicted_Attack_Type"].value_counts())

                with st.expander("📋  View all predictions and flow details"):
                    if active["has_gt"] and active["metrics"] is not None:
                        m = active["metrics"]
                        y_t = m["y_true"]
                        y_p = m["y_pred"]
                        match_series = (y_t == y_p).map({True: "✓ Match", False: "✗ Misclassified"})
                        comparison_df = pd.DataFrame({
                            "True_Attack_Type": y_t.values,
                            "Predicted_Attack_Type": results["Predicted_Attack_Type"].values,
                            "Verdict": match_series.values,
                            "Traffic_Status": results["Traffic_Status"].values,
                        })
                        if "Prediction_Probability" in results.columns:
                            comparison_df["Confidence"] = results["Prediction_Probability"].values
                        full_output = pd.concat([comparison_df, input_df.reset_index(drop=True)], axis=1)
                    else:
                        full_output = pd.concat([results.reset_index(drop=True), input_df.reset_index(drop=True)], axis=1)
                    st.dataframe(full_output, use_container_width=True)

                st.markdown("<hr>", unsafe_allow_html=True)
                st.download_button(
                    label="📥  Download Predictions CSV",
                    data=full_output.to_csv(index=False).encode("utf-8"),
                    file_name="intrusion_detection_predictions.csv",
                    mime="text/csv",
                )

            except Exception as e:
                st.markdown(
                    f'<div class="alert alert-error">⚠️ <strong>Prediction error:</strong> {e}<br>Ensure your CSV contains the required feature columns.</div>',
                    unsafe_allow_html=True,
                )
                if meta:
                    with st.expander("Expected feature columns"):
                        st.write(meta.get("features_numerical", []) + meta.get("features_categorical", []))


# ══════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif page == "Performance":

    st.markdown("""
    <span class="eyebrow">◈ Evaluation · 24,624 test samples · RT-IoT2022</span>
    <h1 class="page-title">Model <em>Performance</em></h1>
    <p class="page-sub">Actual measured results from a held-out 20% stratified test split.
    Five algorithms trained, compared and tuned using RandomizedSearchCV.</p>
    """, unsafe_allow_html=True)

    # ── Live Updated Batch Performance (from Upload or Random Sample) ──
    if "latest_batch_metrics" in st.session_state and st.session_state["latest_batch_metrics"].get("has_ground_truth"):
        bm = st.session_state["latest_batch_metrics"]
        st.markdown(f"""
        <div class="card card-top-line" style="border: 1px solid var(--violet); margin-bottom: 26px;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 8px; flex-wrap:wrap; gap:8px;">
            <span class="section-label" style="color:var(--lime);">UPDATED BATCH EVALUATION · LIVE INFERENCE</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:11px; color:var(--muted);">{bm.get('timestamp')}</span>
          </div>
          <div class="section-title" style="margin-bottom:6px;">Current Batch Metrics ({bm.get('source')})</div>
          <p style="font-size:13.5px; color:var(--lavender); margin:0 0 16px 0;">
            Ground-truth verified evaluation on <strong>{bm.get('total_records')} network flows</strong>.
          </p>
          <div class="kpi-grid">
            <div class="kpi" style="--accent:#C6F66A">
              <span class="kpi-label">Batch Accuracy</span>
              <span class="kpi-value">{bm['accuracy']*100:.2f}%</span>
              <span class="kpi-sub">multi-class verdict</span>
            </div>
            <div class="kpi" style="--accent:#A78BFA">
              <span class="kpi-label">Batch Macro F1</span>
              <span class="kpi-value">{bm['macro_f1']*100:.2f}%</span>
              <span class="kpi-sub">unweighted average</span>
            </div>
            <div class="kpi" style="--accent:#C6F66A">
              <span class="kpi-label">Binary Accuracy</span>
              <span class="kpi-value">{bm['binary_acc']*100:.2f}%</span>
              <span class="kpi-sub">Normal vs Malicious</span>
            </div>
            <div class="kpi" style="--accent:#A78BFA">
              <span class="kpi-label">Binary F1</span>
              <span class="kpi-value">{bm['binary_f1']*100:.2f}%</span>
              <span class="kpi-sub">malicious detection</span>
            </div>
            <div class="kpi" style="--accent:#91D6A5">
              <span class="kpi-label">Weighted F1</span>
              <span class="kpi-value">{bm['weighted_f1']*100:.2f}%</span>
              <span class="kpi-sub">class-weighted</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        if "report_df" in bm and bm["report_df"] is not None:
            with st.expander(f"📋  View Batch Classification Report ({bm.get('source')})"):
                st.dataframe(bm["report_df"], use_container_width=True)

    st.markdown('<span class="section-label">Held-Out Test Baseline</span><div class="section-title">Global Benchmark (24,624 Samples)</div>', unsafe_allow_html=True)

    # Key metrics
    st.markdown("""
    <div class="kpi-grid">
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Multi-Class Accuracy</span>
        <span class="kpi-value">99.81%</span>
        <span class="kpi-sub">12-class test set</span>
      </div>
      <div class="kpi" style="--accent:#A78BFA">
        <span class="kpi-label">Macro F1-Score</span>
        <span class="kpi-value">96.79%</span>
        <span class="kpi-sub">unweighted average</span>
      </div>
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Binary Accuracy</span>
        <span class="kpi-value">99.87%</span>
        <span class="kpi-sub">Normal vs Malicious</span>
      </div>
      <div class="kpi" style="--accent:#A78BFA">
        <span class="kpi-label">Binary F1</span>
        <span class="kpi-value">99.93%</span>
        <span class="kpi-sub">malicious class</span>
      </div>
      <div class="kpi" style="--accent:#C6F66A">
        <span class="kpi-label">Training Time</span>
        <span class="kpi-value">1.3s</span>
        <span class="kpi-sub">Decision Tree</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Model comparison table
    st.markdown('<span class="section-label">Algorithm Comparison</span><div class="section-title">5 Models Benchmarked</div>', unsafe_allow_html=True)

    comparison_path = METRICS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        cdf = pd.read_csv(comparison_path)
        f1_col = "F1 (macro)" if "F1 (macro)" in cdf.columns else cdf.columns[-2]
        best_idx = int(cdf[f1_col].idxmax())
        pct_cols = [c for c in cdf.columns if c not in ("Model", "Training Time")]
        tbl_html = build_html_table(cdf, best_row_idx=best_idx, pct_cols=pct_cols, time_col="Training Time")
        st.markdown(tbl_html, unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert alert-info">Model comparison data not available. Run training first.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Hyperparameter tuning note
    st.markdown("""
    <div class="card">
      <span class="section-label">Hyperparameter Tuning</span>
      <div class="section-title" style="margin-bottom:10px;">RandomizedSearchCV</div>
      <div style="font-size:14px;color:var(--lavender);line-height:1.75;">
        Top 2 models by Macro F1 (Decision Tree + Random Forest) were tuned using
        <span style="color:var(--ivory);font-weight:600;">RandomizedSearchCV</span>
        with <span style="color:var(--lime);">n_iter=10</span>,
        <span style="color:var(--lime);">cv=3</span>,
        scoring=<span style="color:var(--lime);">'f1_macro'</span>, n_jobs=1.<br>
        Explored: max_depth, min_samples_split, min_samples_leaf, class_weight (DT);
        n_estimators, max_features, max_depth (RF).<br>
        Untuned Decision Tree retained the highest Macro F1 and was selected as the final model.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Classification report
    report_path = METRICS_DIR / "final_classification_report.csv"
    if report_path.exists():
        st.markdown('<span class="section-label">Per-Class Breakdown</span><div class="section-title">Classification Report</div>', unsafe_allow_html=True)
        class_names = [
            "ARP_poisioning", "DDOS_Slowloris", "DOS_SYN_Hping",
            "MQTT_Publish", "Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN",
            "NMAP_OS_DETECTION", "NMAP_TCP_scan", "NMAP_UDP_SCAN",
            "NMAP_XMAS_TREE_SCAN", "Thing_Speak", "Wipro_bulb",
            "accuracy", "macro avg", "weighted avg",
        ]
        rdf = pd.read_csv(report_path)
        if len(rdf) == len(class_names):
            rdf.insert(0, "Class", class_names)
        st.dataframe(rdf, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Confusion matrices
    cm_img     = load_image("confusion_matrix.png")
    cm_bin_img = load_image("confusion_matrix_binary.png")
    if cm_img or cm_bin_img:
        st.markdown('<span class="section-label">Visual Diagnostics</span><div class="section-title">Confusion Matrices</div>', unsafe_allow_html=True)
        cm_l, cm_r = st.columns(2, gap="large")
        if cm_img:
            with cm_l: img_panel("confusion_matrix.png · Multi-Class (12 categories)", "#8B5CF6", cm_img)
        if cm_bin_img:
            with cm_r: img_panel("confusion_matrix_binary.png · Normal vs Malicious", "#C6F66A", cm_bin_img)

    # Binary evaluation
    binary_path = METRICS_DIR / "binary_evaluation.csv"
    if binary_path.exists():
        st.markdown('<span class="section-label">Binary Evaluation</span><div class="section-title">Normal vs Malicious Metrics</div>', unsafe_allow_html=True)
        bdf = pd.read_csv(binary_path)
        bdf_display = bdf.copy()
        for col in bdf_display.select_dtypes(include="float").columns:
            bdf_display[col] = bdf_display[col].map(lambda x: f"{x*100:.2f}%")

        bin_header = "".join(f"<th>{c}</th>" for c in bdf_display.columns)
        bin_cells  = "".join(f'<td class="val-good">{v}</td>' for v in bdf_display.iloc[0])
        bin_tbl = (
            f'<div class="tbl-wrap">'
            f'<table>'
            f'<thead><tr>{bin_header}</tr></thead>'
            f'<tbody><tr class="best">{bin_cells}</tr></tbody>'
            f'</table>'
            f'</div>'
        )
        st.markdown(bin_tbl, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 5 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════
elif page == "Features":

    st.markdown("""
    <span class="eyebrow">◈ Explainability · Decision Tree · Gini Impurity</span>
    <h1 class="page-title">Feature <em>Importance</em></h1>
    <p class="page-sub">Which network-flow characteristics matter most?
    Feature importance reveals the top predictors the Decision Tree uses
    to distinguish attack traffic from normal IoT device communication.</p>
    """, unsafe_allow_html=True)

    fl, fr = st.columns([1.1, 1], gap="large")

    with fl:
        top10 = [
            ("id.resp_p",             15.5, "#C6F66A",
             "Destination port — MQTT=1883, SSH=22, scan ports are highly distinctive."),
            ("fwd_last_window_size",  12.1, "#A78BFA",
             "TCP window size — DoS floods use very small or zero windows."),
            ("fwd_URG_flag_count",     9.1, "#C6F66A",
             "URG flag — set in XMAS tree scans (FIN+PSH+URG combination)."),
            ("flow_SYN_flag_count",    9.1, "#A78BFA",
             "SYN count — primary signature of SYN flood DoS attacks."),
            ("cat__service_mqtt",      9.1, "#C6F66A",
             "MQTT service marker — clearly separates normal IoT from scan traffic."),
            ("bwd_pkts_per_sec",       9.0, "#A78BFA",
             "Backward packet rate — scans produce minimal responses."),
            ("cat__service_http",      7.5, "#C6F66A",
             "HTTP service marker — identifies Slowloris HTTP DDoS attacks."),
            ("cat__service_-",         7.2, "#A78BFA",
             "Unknown service — raw scan traffic often has no recognised service."),
            ("flow_iat.min",           7.0, "#C6F66A",
             "Min inter-arrival time — flood attacks are extremely rapid and uniform."),
            ("fwd_subflow_pkts",       3.3, "#A78BFA",
             "Forward subflow packets — burst patterns differ between attack types."),
        ]

        fi_bars = []
        for feat, imp, col, desc in top10:
            bar_w = imp / 15.5 * 100
            fi_item = (
                f'<div style="margin-bottom:14px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">'
                f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:12px;color:var(--ivory);font-weight:500;">{feat}</span>'
                f'<span style="font-size:12px;font-weight:700;color:{col};font-family:\'JetBrains Mono\',monospace;">{imp:.1f}%</span>'
                f'</div>'
                f'<div class="prog-wrap"><div class="prog-fill" style="width:{bar_w:.1f}%;background:{col};"></div></div>'
                f'<div style="font-size:11.5px;color:var(--muted);margin-top:3px;line-height:1.4;">{desc}</div>'
                f'</div>'
            )
            fi_bars.append(fi_item)

        fi_content = "".join(fi_bars)
        st.markdown(
            f'<div class="card card-top-line">'
            f'<span class="section-label">Top 10 Features</span>'
            f'<div class="section-title">Security Significance</div>'
            f'{fi_content}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with fr:
        fi_img = load_image("feature_importance.png")
        fi10   = load_image("feature_importance_top10.png")
        if fi_img:
            img_panel("feature_importance.png · Top 20 Features", "#8B5CF6", fi_img)
        if fi10:
            img_panel("feature_importance_top10.png · Top 10 Features", "#C6F66A", fi10)

    st.markdown("<br>", unsafe_allow_html=True)

    fi_path = METRICS_DIR / "feature_importance.csv"
    if fi_path.exists():
        st.markdown('<span class="section-label">Complete Table</span><div class="section-title">All Feature Importances</div>', unsafe_allow_html=True)
        fi_df = pd.read_csv(fi_path)
        st.dataframe(fi_df, use_container_width=True)
    elif not fi_img:
        st.markdown('<div class="alert alert-info">Feature importance data not available. Run <code>python src/train.py</code> first.</div>', unsafe_allow_html=True)
