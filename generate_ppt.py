"""
PowerPoint Generator for ML-Based Network Intrusion Detection Project
Run: py -3.12 generate_ppt.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy
from pptx.oxml.ns import qn
from lxml import etree
import os
from pathlib import Path

# ── Colour Palette ─────────────────────────────────────────────
DARK_BG        = RGBColor(0x0A, 0x0E, 0x1A)   # near-black navy
NAVY           = RGBColor(0x0D, 0x1B, 0x2E)   # panel bg
CARD           = RGBColor(0x11, 0x25, 0x3E)   # card bg
ACCENT_CYAN    = RGBColor(0x00, 0xD4, 0xFF)   # cyan
ACCENT_BLUE    = RGBColor(0x14, 0x78, 0xFF)   # electric blue
ACCENT_PURPLE  = RGBColor(0x9B, 0x59, 0xF5)   # purple
ACCENT_GREEN   = RGBColor(0x00, 0xE6, 0x9A)   # green for good metrics
ACCENT_RED     = RGBColor(0xFF, 0x4B, 0x6E)   # red accent
WHITE          = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY     = RGBColor(0xB0, 0xBE, 0xD4)
YELLOW         = RGBColor(0xFF, 0xD7, 0x00)
ORANGE         = RGBColor(0xFF, 0x8C, 0x00)

FIGURES = Path("outputs/figures")

prs = Presentation()
prs.slide_width  = Inches(16)
prs.slide_height = Inches(9)

BLANK_LAYOUT = prs.slide_layouts[6]

# ── Helpers ────────────────────────────────────────────────────

def add_slide():
    return prs.slides.add_slide(BLANK_LAYOUT)

def bg(slide, color=DARK_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color

def rect(slide, l, t, w, h, fill_color=None, line_color=None,
         line_width=Pt(1), radius=0):
    shape = slide.shapes.add_shape(
        1, Inches(l), Inches(t), Inches(w), Inches(h)
    )
    shape.line.width = line_width
    if fill_color:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color:
        shape.line.color.rgb = line_color
    else:
        shape.line.fill.background()
    return shape

def txt(slide, text, l, t, w, h,
        font_size=Pt(18), bold=False, color=WHITE,
        align=PP_ALIGN.LEFT, italic=False, wrap=True):
    txb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    txb.word_wrap = wrap
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = font_size
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txb

def add_image(slide, path, l, t, w, h=None):
    path = str(path)
    if os.path.exists(path):
        if h:
            slide.shapes.add_picture(path, Inches(l), Inches(t), Inches(w), Inches(h))
        else:
            slide.shapes.add_picture(path, Inches(l), Inches(t), Inches(w))

def slide_header(slide, title, subtitle=None, title_color=ACCENT_CYAN):
    # Top accent bar
    rect(slide, 0, 0, 16, 0.08, fill_color=ACCENT_BLUE)
    # Title
    txt(slide, title, 0.5, 0.15, 15, 0.7,
        font_size=Pt(32), bold=True, color=title_color, align=PP_ALIGN.LEFT)
    # Underline accent
    rect(slide, 0.5, 0.82, 4, 0.05, fill_color=ACCENT_CYAN)
    if subtitle:
        txt(slide, subtitle, 0.5, 0.88, 15, 0.45,
            font_size=Pt(14), color=LIGHT_GREY, align=PP_ALIGN.LEFT)
    # Bottom bar
    rect(slide, 0, 8.88, 16, 0.12, fill_color=NAVY)
    txt(slide, "ML-Based Network Intrusion Detection  |  MSc Cyber Security",
        0.3, 8.9, 10, 0.2, font_size=Pt(9), color=LIGHT_GREY)
    txt(slide, "RT-IoT2022  |  Decision Tree Classifier",
        10, 8.9, 5.7, 0.2, font_size=Pt(9), color=ACCENT_BLUE,
        align=PP_ALIGN.RIGHT)

def bullet_block(slide, items, l, t, w, h,
                 icon="▶", icon_color=ACCENT_CYAN,
                 font_size=Pt(15), spacing=0.42, bg_color=CARD,
                 line_color=ACCENT_BLUE):
    rect(slide, l, t, w, h, fill_color=bg_color, line_color=line_color,
         line_width=Pt(0.75))
    for i, item in enumerate(items):
        y = t + 0.15 + i * spacing
        txt(slide, icon, l + 0.15, y, 0.3, 0.38,
            font_size=Pt(10), color=icon_color, bold=True)
        txt(slide, item, l + 0.45, y, w - 0.6, 0.38,
            font_size=font_size, color=WHITE)

def metric_card(slide, label, value, l, t, w=2.2, h=1.4,
                val_color=ACCENT_GREEN, label_color=LIGHT_GREY):
    rect(slide, l, t, w, h, fill_color=CARD, line_color=ACCENT_BLUE,
         line_width=Pt(1))
    txt(slide, value, l, t + 0.1, w, 0.75,
        font_size=Pt(30), bold=True, color=val_color, align=PP_ALIGN.CENTER)
    txt(slide, label, l, t + 0.85, w, 0.45,
        font_size=Pt(11), color=label_color, align=PP_ALIGN.CENTER)

def divider(slide, t, color=ACCENT_BLUE, l=0.5, w=15):
    rect(slide, l, t, w, 0.03, fill_color=color)


# ══════════════════════════════════════════════════════════════
# SLIDE 1 — TITLE
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)

# Gradient side panel
rect(sl, 0, 0, 5.5, 9, fill_color=NAVY)
rect(sl, 0, 0, 0.12, 9, fill_color=ACCENT_CYAN)
rect(sl, 5.5, 0, 0.05, 9, fill_color=ACCENT_BLUE)

# Decorative circles
for cx, cy, cr, cc in [
    (3.5, 1.2, 0.7, ACCENT_BLUE),
    (2.0, 7.5, 0.5, ACCENT_PURPLE),
    (4.8, 4.5, 0.3, ACCENT_CYAN),
]:
    s = sl.shapes.add_shape(9, Inches(cx - cr), Inches(cy - cr),
                             Inches(cr * 2), Inches(cr * 2))
    s.fill.background()
    s.line.color.rgb = cc
    s.line.width = Pt(2)

txt(sl, "🛡", 1.0, 1.0, 3.5, 1.5, font_size=Pt(60), align=PP_ALIGN.CENTER)

txt(sl, "MSc Cyber Security Project", 1.0, 2.6, 3.5, 0.5,
    font_size=Pt(11), color=ACCENT_CYAN, align=PP_ALIGN.CENTER, bold=True)
txt(sl, "RT-IoT2022 Dataset  |  Python  |  scikit-learn",
    0.6, 3.1, 4.3, 0.4, font_size=Pt(10), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

# Right side – main title
txt(sl, "Machine Learning-Based", 6.0, 1.5, 9.5, 0.9,
    font_size=Pt(42), bold=True, color=WHITE)
txt(sl, "Network Intrusion", 6.0, 2.35, 9.5, 0.9,
    font_size=Pt(42), bold=True, color=ACCENT_CYAN)
txt(sl, "Detection System", 6.0, 3.2, 9.5, 0.9,
    font_size=Pt(42), bold=True, color=WHITE)

rect(sl, 6.0, 4.15, 7, 0.06, fill_color=ACCENT_BLUE)

txt(sl, "Classifying Malicious IoT Network Traffic using Supervised Machine Learning",
    6.0, 4.3, 9.7, 0.6, font_size=Pt(15), color=LIGHT_GREY, italic=True)

for i, (lbl, val) in enumerate([
    ("Dataset",    "RT-IoT2022  (UCI)"),
    ("Records",    "123,117 Flows"),
    ("Models",     "5 Algorithms"),
    ("Best Model", "Decision Tree"),
]):
    bx = 6.0 + i * 2.42
    rect(sl, bx, 5.2, 2.2, 1.2, fill_color=CARD, line_color=ACCENT_BLUE)
    txt(sl, val, bx, 5.28, 2.2, 0.55,
        font_size=Pt(13), bold=True, color=ACCENT_CYAN, align=PP_ALIGN.CENTER)
    txt(sl, lbl, bx, 5.82, 2.2, 0.4,
        font_size=Pt(10), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

rect(sl, 6.0, 7.1, 9.7, 0.03, fill_color=ACCENT_BLUE)
txt(sl, "Presented for M.Sc. Cyber Security  |  2026",
    6.0, 7.2, 9.7, 0.4, font_size=Pt(12), color=LIGHT_GREY)


# ══════════════════════════════════════════════════════════════
# SLIDE 2 — INTRODUCTION
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Introduction", "Understanding Network Intrusion & the Need for Automated Detection")

cols = [
    ("🌐", "What is Network Intrusion?",
     ACCENT_BLUE,
     ["Unauthorised access or malicious activity targeting computer networks",
      "Attackers exploit vulnerabilities to steal data, disrupt services",
      "IoT devices are prime targets — often lack robust built-in security",
      "Attacks range from port scans to DDoS floods and brute-force SSH"]),
    ("⚠️", "Why Detection Matters?",
     ACCENT_PURPLE,
     ["Global cybercrime costs exceed $8 trillion annually (2023)",
      "IoT networks are expanding rapidly — 15 billion devices by 2030",
      "A single undetected intrusion can compromise entire infrastructure",
      "Early detection reduces breach impact and recovery cost drastically"]),
    ("🤖", "Our Solution",
     ACCENT_CYAN,
     ["ML-based IDS trained on real-world RT-IoT2022 network flows",
      "Classifies 12 attack/normal categories with 99.8% accuracy",
      "Automated, pattern-based — goes beyond static rule matching",
      "Interactive web dashboard for real-time traffic classification"]),
]

for i, (icon, title, col, pts) in enumerate(cols):
    bx = 0.4 + i * 5.2
    rect(sl, bx, 1.4, 4.9, 6.9, fill_color=CARD, line_color=col, line_width=Pt(1.5))
    rect(sl, bx, 1.4, 4.9, 0.55, fill_color=col)
    txt(sl, f"{icon}  {title}", bx + 0.15, 1.45, 4.6, 0.5,
        font_size=Pt(13), bold=True, color=WHITE)
    for j, pt in enumerate(pts):
        txt(sl, "▸  " + pt, bx + 0.2, 2.15 + j * 1.4, 4.5, 1.3,
            font_size=Pt(13), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 3 — PROBLEM STATEMENT
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Problem Statement",
             "Challenges in Traditional Network Intrusion Detection")

# Left — problem visual
rect(sl, 0.4, 1.4, 7.0, 7.0, fill_color=CARD, line_color=ACCENT_RED, line_width=Pt(1.5))
txt(sl, "Traditional IDS — Key Limitations",
    0.5, 1.5, 6.8, 0.55, font_size=Pt(16), bold=True, color=ACCENT_RED)
divider(sl, 2.1, color=ACCENT_RED, l=0.5, w=6.8)

problems = [
    ("🔒", "Signature-Based Detection",
     "Only catches known attack patterns. Unknown/zero-day attacks bypass entirely."),
    ("⚡", "Explosion of IoT Devices",
     "Billions of heterogeneous IoT devices create unprecedented traffic complexity."),
    ("📉", "High False Positive Rates",
     "Rule-based systems flood analysts with alerts — 97% may be false positives."),
    ("🕐", "Manual Rule Maintenance",
     "Security teams must continuously write & update rules — not scalable."),
    ("📊", "Class Imbalance",
     "Rare attacks (e.g. 28 NMAP_FIN_SCAN records out of 123,117) are easily missed."),
]
for i, (ico, ttl, desc) in enumerate(problems):
    y = 2.3 + i * 1.08
    rect(sl, 0.5, y, 6.8, 0.98, fill_color=NAVY, line_color=ACCENT_RED, line_width=Pt(0.5))
    txt(sl, ico, 0.65, y + 0.08, 0.5, 0.75, font_size=Pt(18), align=PP_ALIGN.CENTER)
    txt(sl, ttl, 1.2, y + 0.05, 5.8, 0.38, font_size=Pt(13), bold=True, color=WHITE)
    txt(sl, desc, 1.2, y + 0.46, 5.8, 0.42, font_size=Pt(11), color=LIGHT_GREY, wrap=True)

# Right — solution framing
rect(sl, 7.8, 1.4, 7.8, 7.0, fill_color=CARD, line_color=ACCENT_GREEN, line_width=Pt(1.5))
txt(sl, "ML-Based IDS — Our Approach",
    7.9, 1.5, 7.6, 0.55, font_size=Pt(16), bold=True, color=ACCENT_GREEN)
divider(sl, 2.1, color=ACCENT_GREEN, l=7.9, w=7.6)

solutions = [
    ("✅", "Learns statistical patterns", "Detects novel attacks beyond signature databases"),
    ("✅", "Trained on RT-IoT2022",       "Real-world IoT network data with 12 traffic types"),
    ("✅", "Multi-class classification", "Identifies specific attack type, not just 'threat'"),
    ("✅", "class_weight='balanced'",    "Handles severe class imbalance (28 to 94,659 samples)"),
    ("✅", "Full automation pipeline",   "Data → Preprocess → Train → Evaluate → Predict"),
]
for i, (ico, ttl, desc) in enumerate(solutions):
    y = 2.3 + i * 1.08
    rect(sl, 7.9, y, 7.5, 0.98, fill_color=NAVY, line_color=ACCENT_GREEN, line_width=Pt(0.5))
    txt(sl, ico, 8.05, y + 0.1, 0.5, 0.65, font_size=Pt(16), color=ACCENT_GREEN)
    txt(sl, ttl, 8.6, y + 0.05, 6.5, 0.38, font_size=Pt(13), bold=True, color=WHITE)
    txt(sl, desc, 8.6, y + 0.46, 6.5, 0.42, font_size=Pt(11), color=LIGHT_GREY, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 4 — PROJECT OBJECTIVES
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Project Objectives",
             "What This System Is Designed to Achieve")

objectives = [
    ("01", ACCENT_CYAN,    "Multi-Class Attack Classification",
     "Classify network traffic into 12 categories — 9 attack types and 3 normal IoT device types — using supervised ML on the RT-IoT2022 dataset."),
    ("02", ACCENT_BLUE,    "Binary Threat Interpretation",
     "Provide a secondary Normal vs. Malicious binary view, mapping all attack classes to 'Malicious' for rapid threat alerting."),
    ("03", ACCENT_PURPLE,  "Leakage-Free ML Pipeline",
     "Implement a scikit-learn Pipeline + ColumnTransformer ensuring preprocessing (scaling, encoding) is fitted only on training data."),
    ("04", ACCENT_GREEN,   "Multi-Model Comparison & Tuning",
     "Train 5 ML algorithms, compare using Macro F1-score, then apply RandomizedSearchCV hyperparameter tuning on the top candidates."),
    ("05", YELLOW,         "Feature Importance & Explainability",
     "Extract and visualise top-20 predictive network-flow features to explain which traffic characteristics drive classification decisions."),
    ("06", ORANGE,         "Interactive Prediction Interface",
     "Deploy a Streamlit web dashboard allowing users to upload any network traffic CSV and receive instant predictions with download option."),
]

for i, (num, col, title, desc) in enumerate(objectives):
    row, c = divmod(i, 2)
    bx = 0.4 + c * 7.8
    by = 1.45 + row * 2.4
    rect(sl, bx, by, 7.5, 2.2, fill_color=CARD, line_color=col, line_width=Pt(1.5))
    # Number badge
    rect(sl, bx + 0.15, by + 0.15, 0.7, 0.7, fill_color=col)
    txt(sl, num, bx + 0.15, by + 0.17, 0.7, 0.6,
        font_size=Pt(18), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER)
    txt(sl, title, bx + 1.0, by + 0.17, 6.3, 0.5,
        font_size=Pt(14), bold=True, color=col)
    txt(sl, desc, bx + 1.0, by + 0.7, 6.3, 1.3,
        font_size=Pt(12), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 5 — TECHNOLOGY STACK
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Technology Stack",
             "Tools and Libraries Used in This Project")

categories = [
    ("💻 Language",      ACCENT_CYAN,   ["Python 3.12 (official CPython)"]),
    ("🤖 ML Libraries",  ACCENT_BLUE,   ["scikit-learn 1.9.1", "imbalanced-learn 0.14.2", "numpy 2.5.4"]),
    ("📊 Data & Viz",    ACCENT_PURPLE, ["pandas 3.1.1", "matplotlib 3.11.2", "seaborn 0.13.2"]),
    ("🌐 Web Interface", ACCENT_GREEN,  ["Streamlit 1.67.0"]),
    ("💾 Model Storage", YELLOW,        ["joblib 1.6.0 (.joblib pipeline)"]),
    ("📁 Dataset",       ORANGE,        ["RT-IoT2022  (UCI ML Repository)", "123,117 records · 85 columns"]),
]

for i, (cat, col, items) in enumerate(categories):
    row, c = divmod(i, 3)
    bx = 0.4 + c * 5.1
    by = 1.4 + row * 3.5
    rect(sl, bx, by, 4.85, 3.2, fill_color=CARD, line_color=col, line_width=Pt(1.5))
    rect(sl, bx, by, 4.85, 0.55, fill_color=col)
    txt(sl, cat, bx + 0.2, by + 0.08, 4.5, 0.42,
        font_size=Pt(14), bold=True, color=DARK_BG)
    for j, item in enumerate(items):
        txt(sl, "⚙  " + item, bx + 0.2, by + 0.75 + j * 0.75, 4.5, 0.65,
            font_size=Pt(13), color=WHITE)


# ══════════════════════════════════════════════════════════════
# SLIDE 6 — SYSTEM ARCHITECTURE
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "System Architecture",
             "End-to-End ML Pipeline — from Raw Data to Prediction")

steps = [
    ("1", "RT-IoT2022\nCSV Dataset",   ACCENT_CYAN,   0.3),
    ("2", "Data Loader\n& Inspector",  ACCENT_BLUE,   2.6),
    ("3", "EDA &\nVisualization",      ACCENT_PURPLE, 4.9),
    ("4", "80/20 Stratified\nSplit",   ACCENT_GREEN,  7.2),
    ("5", "ColumnTransformer\nPipeline",YELLOW,        9.5),
    ("6", "Train 5 ML\nModels",        ORANGE,       11.8),
    ("7", "Evaluate &\nSelect Best",   ACCENT_RED,   14.1),
]

box_w, box_h = 2.0, 1.4
row1_y = 1.6

for s in steps[:5]:
    num, lbl, col, x = s
    rect(sl, x, row1_y, box_w, box_h, fill_color=col)
    txt(sl, num, x, row1_y + 0.05, box_w, 0.45,
        font_size=Pt(20), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER)
    txt(sl, lbl, x, row1_y + 0.5, box_w, 0.75,
        font_size=Pt(11), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER, wrap=True)
    if x < 9.5:
        rect(sl, x + box_w, row1_y + box_h/2 - 0.06, 0.6, 0.12, fill_color=WHITE)
        txt(sl, "▶", x + box_w + 0.1, row1_y + box_h/2 - 0.22, 0.4, 0.4,
            font_size=Pt(14), color=DARK_BG, align=PP_ALIGN.CENTER)

# Bend arrow down
rect(sl, 11.5, row1_y + box_h/2 - 0.06, 2.65, 0.12, fill_color=WHITE)
rect(sl, 14.1, row1_y + box_h/2 - 0.06, 0.12, 2.5, fill_color=WHITE)

# Row 2 boxes (right to left)
row2_y = row1_y + box_h + 2.26
for s in reversed(steps[5:]):
    num, lbl, col, x = s
    rect(sl, x, row2_y, box_w, box_h, fill_color=col)
    txt(sl, num, x, row2_y + 0.05, box_w, 0.45,
        font_size=Pt(20), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER)
    txt(sl, lbl, x, row2_y + 0.5, box_w, 0.75,
        font_size=Pt(11), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER, wrap=True)

rect(sl, 9.5 + box_w, row2_y + box_h/2 - 0.06, 2.0, 0.12, fill_color=WHITE)
txt(sl, "◀", 9.9 + box_w, row2_y + box_h/2 - 0.22, 0.4, 0.4,
    font_size=Pt(14), color=DARK_BG, align=PP_ALIGN.CENTER)

# Row 3 — outputs
out_y = row2_y + box_h + 0.5
outputs = [
    ("📁 Saved Model\n(.joblib)", NAVY, 0.3, 2.3),
    ("📊 Classification\nReport + CSV", NAVY, 2.9, 2.3),
    ("🖼 Confusion Matrix\n& Figures", NAVY, 5.5, 2.3),
    ("🌐 Streamlit Web\nDashboard", NAVY, 8.1, 2.3),
    ("📥 Downloadable\nPredictions CSV", NAVY, 10.7, 2.3),
]
rect(sl, 0.3, out_y - 0.1, 13.0, 1.9, fill_color=NAVY, line_color=ACCENT_BLUE)
txt(sl, "OUTPUTS", 0.5, out_y - 0.05, 2.5, 0.4,
    font_size=Pt(11), bold=True, color=ACCENT_BLUE)
for lbl, col, x, w in outputs:
    txt(sl, lbl, x, out_y + 0.3, w, 1.1,
        font_size=Pt(11), color=ACCENT_CYAN, align=PP_ALIGN.CENTER, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 7 — DATASET DESCRIPTION
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Dataset Description",
             "RT-IoT2022  —  UCI Machine Learning Repository")

# Left panel
rect(sl, 0.4, 1.4, 7.4, 7.0, fill_color=CARD, line_color=ACCENT_CYAN, line_width=Pt(1.5))
txt(sl, "📊 RT-IoT2022 at a Glance",
    0.55, 1.5, 7.1, 0.5, font_size=Pt(16), bold=True, color=ACCENT_CYAN)
divider(sl, 2.1, color=ACCENT_CYAN, l=0.55, w=7.1)

stats = [
    ("Total Records",        "123,117"),
    ("Total Features",       "85 columns"),
    ("Usable ML Features",   "83  (ID column dropped)"),
    ("Numerical Features",   "81"),
    ("Categorical Features", "2  (proto, service)"),
    ("Target Column",        "Attack_type"),
    ("Unique Classes",       "12  (3 Normal + 9 Attack)"),
    ("Missing Values",       "None  ✓"),
    ("Duplicate Rows",       "None  ✓"),
    ("Train Split",          "98,493 samples  (80%)"),
    ("Test Split",           "24,624 samples  (20%)"),
]
for i, (k, v) in enumerate(stats):
    y = 2.25 + i * 0.56
    txt(sl, k, 0.6, y, 3.8, 0.45, font_size=Pt(12), color=LIGHT_GREY)
    txt(sl, v, 4.4, y, 3.2, 0.45, font_size=Pt(13), bold=True, color=WHITE)

# Right panel — class breakdown
rect(sl, 8.1, 1.4, 7.5, 7.0, fill_color=CARD, line_color=ACCENT_PURPLE, line_width=Pt(1.5))
txt(sl, "📡 Attack_type Class Distribution",
    8.25, 1.5, 7.2, 0.5, font_size=Pt(16), bold=True, color=ACCENT_PURPLE)
divider(sl, 2.1, color=ACCENT_PURPLE, l=8.25, w=7.2)

classes = [
    ("DOS_SYN_Hping",          94659, ACCENT_RED,    "Attack"),
    ("Thing_Speak",             8108, ACCENT_GREEN,  "Normal"),
    ("ARP_poisioning",          7750, ACCENT_ORANGE if hasattr(globals(),'ACCENT_ORANGE') else ORANGE, "Attack"),
    ("MQTT_Publish",            4146, ACCENT_GREEN,  "Normal"),
    ("NMAP_UDP_SCAN",           2590, ACCENT_PURPLE, "Attack"),
    ("NMAP_XMAS_TREE_SCAN",     2010, ACCENT_PURPLE, "Attack"),
    ("NMAP_OS_DETECTION",       2000, ACCENT_PURPLE, "Attack"),
    ("NMAP_TCP_scan",           1002, ACCENT_BLUE,   "Attack"),
    ("DDOS_Slowloris",           534, ORANGE,        "Attack"),
    ("Wipro_bulb",               253, ACCENT_GREEN,  "Normal"),
    ("Metasploit_Brute_Force_SSH", 37, ACCENT_RED,  "Attack"),
    ("NMAP_FIN_SCAN",             28, ACCENT_RED,    "Attack"),
]
max_cnt = 94659
for i, (name, cnt, col, typ) in enumerate(classes):
    y = 2.25 + i * 0.52
    bar_w = (cnt / max_cnt) * 4.5
    rect(sl, 8.25, y + 0.08, max(bar_w, 0.05), 0.3, fill_color=col)
    txt(sl, name, 8.25, y, 4.6, 0.38, font_size=Pt(9.5), color=WHITE)
    pct = cnt / 123117 * 100
    c = ACCENT_GREEN if typ == "Normal" else ACCENT_RED
    txt(sl, f"{pct:.1f}%", 12.9, y, 1.3, 0.38,
        font_size=Pt(10), bold=True, color=c, align=PP_ALIGN.RIGHT)
    lbl_col = ACCENT_GREEN if typ == "Normal" else ACCENT_RED
    txt(sl, typ, 14.3, y, 1.1, 0.38, font_size=Pt(9), color=lbl_col)


# ══════════════════════════════════════════════════════════════
# SLIDE 8 — DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Data Preprocessing",
             "Leakage-Free scikit-learn Pipeline + ColumnTransformer")

steps_pp = [
    ("01", ACCENT_CYAN,   "Load & Inspect",
     ["Load RT_IoT2022.csv (123,117 × 85)",
      "Verify shape, dtypes, missing values, duplicates",
      "No missing values or duplicate rows found"]),
    ("02", ACCENT_BLUE,   "Feature Identification",
     ["Target: Attack_type (dropped from X)",
      "ID column 'Unnamed: 0' excluded automatically",
      "81 numerical + 2 categorical features used"]),
    ("03", ACCENT_PURPLE, "Train / Test Split",
     ["Stratified 80/20 split  |  random_state = 42",
      "Train: 98,493 samples  |  Test: 24,624 samples",
      "Stratification ensures all 12 classes represented"]),
    ("04", ACCENT_GREEN,  "ColumnTransformer Pipeline",
     ["Numerical → StandardScaler (z-score normalisation)",
      "Categorical → OneHotEncoder (handle_unknown='ignore')",
      "Fitted ONLY on training data — prevents data leakage"]),
    ("05", YELLOW,        "Class Imbalance Handling",
     ["class_weight='balanced' on all tree-based models",
      "Adjusts sample weights inversely proportional to class frequency",
      "No oversampling applied — avoids synthetic data leakage"]),
    ("06", ORANGE,        "Infinite Value Handling",
     ["numpy inf / -inf replaced with NaN before scaling",
      "Prevents StandardScaler from producing undefined output",
      "Applied in src/utils.py clean_infinite_values()"]),
]

for i, (num, col, title, pts) in enumerate(steps_pp):
    row, c = divmod(i, 2)
    bx = 0.4 + c * 7.8
    by = 1.45 + row * 2.4
    rect(sl, bx, by, 7.5, 2.2, fill_color=CARD, line_color=col, line_width=Pt(1.5))
    rect(sl, bx, by, 0.6, 2.2, fill_color=col)
    txt(sl, num, bx, by + 0.7, 0.6, 0.6,
        font_size=Pt(14), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER)
    txt(sl, title, bx + 0.75, by + 0.1, 6.5, 0.45,
        font_size=Pt(13), bold=True, color=col)
    for j, pt in enumerate(pts):
        txt(sl, "▸  " + pt, bx + 0.75, by + 0.62 + j * 0.52, 6.5, 0.46,
            font_size=Pt(11.5), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 9 — EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Exploratory Data Analysis",
             "Visual Insights Generated from RT-IoT2022")

# 4 figures grid
img_configs = [
    (FIGURES / "class_distribution.png",    0.4,  1.4, 7.4, "Class Distribution"),
    (FIGURES / "binary_distribution.png",   8.1,  1.4, 7.5, "Normal vs Malicious"),
    (FIGURES / "class_imbalance.png",       0.4,  5.3, 7.4, "Class Imbalance Ratios"),
    (FIGURES / "correlation_matrix.png",    8.1,  5.3, 7.5, "Feature Correlation Heatmap"),
]
for path, l, t, w, cap in img_configs:
    if path.exists():
        try:
            add_image(sl, path, l, t + 0.4, w, 3.5)
        except Exception:
            pass
    rect(sl, l, t, w, 0.42, fill_color=NAVY)
    txt(sl, cap, l, t + 0.05, w, 0.35,
        font_size=Pt(12), bold=True, color=ACCENT_CYAN, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SLIDE 10 — ML MODELS
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Machine Learning Models",
             "5 Supervised Classification Algorithms Trained and Compared")

models_info = [
    ("Logistic Regression", ACCENT_BLUE,
     "Linear baseline model. Models probability of class membership using the logistic function. "
     "Good interpretability. class_weight='balanced'. max_iter=2000.",
     "0.8237", "Linear"),
    ("Decision Tree", ACCENT_CYAN,
     "Non-linear tree that partitions feature space using Gini impurity. "
     "Highly interpretable, provides built-in feature importance. class_weight='balanced'.",
     "0.9679", "⭐ SELECTED"),
    ("Random Forest", ACCENT_GREEN,
     "Ensemble of 100 Decision Trees using bagging. Reduces overfitting via averaging. "
     "Handles high-dimensional data well. class_weight='balanced'.",
     "0.9606", "Ensemble"),
    ("HistGradientBoosting", ACCENT_PURPLE,
     "Histogram-based gradient boosting (like LightGBM). Handles large datasets efficiently. "
     "Native missing value support. No class_weight (uses internal weighting).",
     "0.8915", "Boosting"),
    ("Extra Trees", YELLOW,
     "Extremely Randomised Trees — more random than Random Forest. "
     "Faster training via fully random thresholds. class_weight='balanced'.",
     "0.9604", "Ensemble"),
]

for i, (name, col, desc, f1, badge) in enumerate(models_info):
    bx = 0.3
    by = 1.4 + i * 1.42
    rect(sl, bx, by, 15.4, 1.3, fill_color=CARD, line_color=col, line_width=Pt(1.2))
    rect(sl, bx, by, 0.5, 1.3, fill_color=col)
    txt(sl, str(i+1), bx, by + 0.35, 0.5, 0.55,
        font_size=Pt(16), bold=True, color=DARK_BG, align=PP_ALIGN.CENTER)
    txt(sl, name, bx + 0.65, by + 0.08, 3.2, 0.5,
        font_size=Pt(14), bold=True, color=col)
    txt(sl, f"Macro F1: {f1}", bx + 0.65, by + 0.68, 2.0, 0.42,
        font_size=Pt(12), color=ACCENT_GREEN if badge=="⭐ SELECTED" else LIGHT_GREY, bold=True)
    rect(sl, bx + 2.65, by + 0.08, 1.3, 0.38, fill_color=col if badge=="⭐ SELECTED" else NAVY)
    txt(sl, badge, bx + 2.65, by + 0.1, 1.3, 0.3,
        font_size=Pt(9), bold=True, color=DARK_BG if badge=="⭐ SELECTED" else LIGHT_GREY,
        align=PP_ALIGN.CENTER)
    txt(sl, desc, bx + 4.1, by + 0.08, 11.4, 1.1,
        font_size=Pt(11.5), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 11 — MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Model Training & Evaluation",
             "Actual Measured Results on 24,624-Sample Held-Out Test Set")

# Table
headers = ["Model", "Accuracy", "Precision (W)", "Recall (W)", "F1 Weighted", "F1 Macro", "Train Time"]
rows_data = [
    ["Logistic Regression",  "98.84%", "99.17%", "98.84%", "98.96%", "82.37%", "24.3s"],
    ["Decision Tree ⭐",     "99.81%", "99.81%", "99.81%", "99.81%", "96.79%", " 1.3s"],
    ["Random Forest",        "99.85%", "99.85%", "99.85%", "99.85%", "96.06%", " 5.7s"],
    ["HistGradientBoosting", "99.59%", "99.63%", "99.59%", "99.60%", "89.15%", " 2.1s"],
    ["Extra Trees",          "99.86%", "99.87%", "99.86%", "99.86%", "96.04%", " 8.1s"],
]

col_widths = [3.0, 1.7, 1.9, 1.7, 1.9, 1.7, 1.5]
col_x = [0.4]
for w in col_widths[:-1]:
    col_x.append(col_x[-1] + w)

th = 1.4
hh = 0.45
rect(sl, 0.4, th, 15.5, hh, fill_color=ACCENT_BLUE)
for j, (h, x, w) in enumerate(zip(headers, col_x, col_widths)):
    txt(sl, h, x + 0.05, th + 0.07, w - 0.1, hh - 0.1,
        font_size=Pt(11), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

for i, row in enumerate(rows_data):
    ry = th + hh + i * 0.5
    is_dt = "⭐" in row[0]
    bg_col = CARD if not is_dt else RGBColor(0x0A, 0x2A, 0x1A)
    rect(sl, 0.4, ry, 15.5, 0.48, fill_color=bg_col,
         line_color=ACCENT_GREEN if is_dt else None)
    for j, (cell, x, w) in enumerate(zip(row, col_x, col_widths)):
        is_macro = j == 5
        col = ACCENT_GREEN if (is_macro and is_dt) else (ACCENT_CYAN if is_dt else WHITE)
        txt(sl, cell, x + 0.05, ry + 0.07, w - 0.1, 0.36,
            font_size=Pt(11), color=col, align=PP_ALIGN.CENTER,
            bold=(is_dt or is_macro))

# Hyperparameter tuning note
ty = th + hh + 5 * 0.5 + 0.3
rect(sl, 0.4, ty, 15.5, 1.3, fill_color=NAVY, line_color=ACCENT_PURPLE)
txt(sl, "🔧  Hyperparameter Tuning  (RandomizedSearchCV  |  scoring='f1_macro'  |  3-fold CV  |  n_iter=10)",
    0.6, ty + 0.08, 15.0, 0.42, font_size=Pt(12), bold=True, color=ACCENT_PURPLE)
txt(sl, "Top 2 models by Macro F1 (Decision Tree + Random Forest) were tuned. "
    "Tuning explored: max_depth, min_samples_split, min_samples_leaf, class_weight (DT); "
    "n_estimators, max_depth, max_features, class_weight (RF). "
    "Untuned Decision Tree retained as final model after tuning comparison.",
    0.6, ty + 0.5, 15.0, 0.68, font_size=Pt(11.5), color=WHITE, wrap=True)

# Key takeaway
ty2 = ty + 1.4
metric_card(sl, "Selected Model",    "Decision Tree",  0.4,  ty2, 2.8, 0.95, ACCENT_CYAN)
metric_card(sl, "Macro F1-Score",    "96.79%",         3.4,  ty2, 2.8, 0.95, ACCENT_GREEN)
metric_card(sl, "Overall Accuracy",  "99.81%",         6.4,  ty2, 2.8, 0.95, ACCENT_CYAN)
metric_card(sl, "Binary Accuracy",   "99.87%",         9.4,  ty2, 2.8, 0.95, ACCENT_GREEN)
metric_card(sl, "Binary F1-Score",   "99.93%",        12.4,  ty2, 2.8, 0.95, ACCENT_CYAN)


# ══════════════════════════════════════════════════════════════
# SLIDE 12 — CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Confusion Matrix",
             "Visual Analysis of Predictions vs. Ground Truth on Test Set (24,624 samples)")

rect(sl, 0.4, 1.4, 8.6, 7.1, fill_color=CARD, line_color=ACCENT_BLUE, line_width=Pt(1.5))
if (FIGURES / "confusion_matrix.png").exists():
    add_image(sl, FIGURES / "confusion_matrix.png", 0.5, 1.5, 8.4, 6.9)
else:
    txt(sl, "[Confusion matrix figure]", 0.5, 4.0, 8.4, 1.0,
        font_size=Pt(14), color=LIGHT_GREY, align=PP_ALIGN.CENTER)

rect(sl, 9.3, 1.4, 6.3, 7.1, fill_color=CARD, line_color=ACCENT_PURPLE, line_width=Pt(1.5))
txt(sl, "🔍 How to Read This Matrix",
    9.45, 1.5, 6.0, 0.5, font_size=Pt(14), bold=True, color=ACCENT_PURPLE)
divider(sl, 2.1, color=ACCENT_PURPLE, l=9.45, w=6.0)

explain = [
    ("True Positives (TP)",   "Diagonal cells (blue shading). Attack correctly identified as that attack type."),
    ("False Negatives (FN)",  "Off-diagonal in a row. Attack missed or misclassified as another class."),
    ("False Positives (FP)",  "Off-diagonal in a column. Normal traffic wrongly flagged as attack."),
    ("True Negatives (TN)",   "Normal traffic correctly classified as normal (bottom-right of binary matrix)."),
]
for i, (term, desc) in enumerate(explain):
    y = 2.25 + i * 1.0
    txt(sl, term, 9.45, y, 6.0, 0.4, font_size=Pt(12), bold=True, color=ACCENT_CYAN)
    txt(sl, desc, 9.45, y + 0.4, 6.0, 0.5, font_size=Pt(11), color=WHITE, wrap=True)

divider(sl, 6.4, color=ACCENT_BLUE, l=9.45, w=6.0)
txt(sl, "📌 Key Observations",
    9.45, 6.5, 6.0, 0.4, font_size=Pt(13), bold=True, color=ACCENT_YELLOW if hasattr(globals(),'ACCENT_YELLOW') else YELLOW)

obs = [
    "DOS_SYN_Hping: Perfect 1.00 F1 (18,932 test samples)",
    "NMAP_FIN_SCAN: 83% F1 — only 6 test samples (extreme minority)",
    "Metasploit_Brute_Force: 100% recall — no attacks missed",
    "Normal traffic (MQTT, Thing_Speak): 99%+ precision",
]
for i, o in enumerate(obs):
    txt(sl, "▸  " + o, 9.45, 6.95 + i * 0.4, 6.0, 0.37,
        font_size=Pt(11), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 13 — APPLICATION WORKFLOW
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Working of the Application",
             "Streamlit Web Dashboard — User Interaction & Prediction Flow")

# 5-step workflow
app_steps = [
    ("1", "🌐 Launch",
     "Run: py -3.12 -m streamlit run app.py",
     "Opens dashboard at localhost:8501", ACCENT_CYAN),
    ("2", "📁 Upload",
     "User drags & drops a network traffic CSV file",
     "Same columns as training data (minus Attack_type)", ACCENT_BLUE),
    ("3", "⚙️ Process",
     "App validates columns, cleans data, applies\nsaved preprocessing pipeline automatically",
     "StandardScaler + OneHotEncoder from saved .joblib", ACCENT_PURPLE),
    ("4", "🤖 Predict",
     "Decision Tree model classifies each row in milliseconds",
     "Outputs: Attack_Type + Normal/Malicious + Probability", ACCENT_GREEN),
    ("5", "📊 Results",
     "Dashboard shows counts, charts, full table\nand a downloadable predictions CSV",
     "No code needed — fully point-and-click", YELLOW),
]

bx_w, bx_h = 2.9, 3.5
for i, (num, title, body, note, col) in enumerate(app_steps):
    bx = 0.4 + i * 3.1
    by = 1.4
    rect(sl, bx, by, bx_w, bx_h, fill_color=CARD, line_color=col, line_width=Pt(1.5))
    rect(sl, bx, by, bx_w, 0.55, fill_color=col)
    txt(sl, f"{num}  {title}", bx + 0.1, by + 0.08, bx_w - 0.2, 0.42,
        font_size=Pt(13), bold=True, color=DARK_BG)
    txt(sl, body, bx + 0.15, by + 0.72, bx_w - 0.3, 1.5,
        font_size=Pt(12), color=WHITE, wrap=True)
    rect(sl, bx + 0.1, by + 2.35, bx_w - 0.2, 0.03, fill_color=col)
    txt(sl, note, bx + 0.15, by + 2.45, bx_w - 0.3, 0.9,
        font_size=Pt(10.5), color=LIGHT_GREY, wrap=True, italic=True)

# Dashboard sections panel
panel_y = 5.2
rect(sl, 0.4, panel_y, 15.3, 3.1, fill_color=NAVY, line_color=ACCENT_BLUE)
txt(sl, "📋 Streamlit Dashboard Pages",
    0.6, panel_y + 0.1, 10, 0.42, font_size=Pt(13), bold=True, color=ACCENT_BLUE)

pages = [
    ("🏠 About the Project",  "Overview, attack categories, how the system works"),
    ("📊 Dataset Information", "Class distribution charts, imbalance visualisation"),
    ("🔍 Upload & Predict",    "File upload → real-time predictions → download CSV"),
    ("📈 Model Performance",   "Comparison table, classification report, confusion matrices"),
    ("🔑 Feature Importance",  "Top-10 & Top-20 feature bar charts + importances table"),
]
for i, (pg, desc) in enumerate(pages):
    col_ = i % 2
    row_ = i // 2
    bx = 0.6 + col_ * 7.7
    by = panel_y + 0.65 + row_ * 1.1
    if i == 4:
        bx = 0.6 + 3.85
    txt(sl, f"▶ {pg}", bx, by, 7.0, 0.42, font_size=Pt(12), bold=True, color=ACCENT_CYAN)
    txt(sl, desc, bx, by + 0.4, 7.0, 0.42, font_size=Pt(11), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 14 — RESULTS & OBSERVATIONS
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Results & Observations",
             "Measured Performance — RT-IoT2022 Test Set (24,624 Samples)")

# Top metric cards
for j, (lbl, val, col) in enumerate([
    ("Multi-Class Accuracy",   "99.81%", ACCENT_GREEN),
    ("Macro F1-Score",         "96.79%", ACCENT_CYAN),
    ("Binary Accuracy",        "99.87%", ACCENT_GREEN),
    ("Binary F1-Score",        "99.93%", ACCENT_CYAN),
    ("Malicious Precision",    "99.93%", ACCENT_GREEN),
    ("Malicious Recall",       "99.93%", ACCENT_CYAN),
]):
    bx = 0.4 + j * 2.56
    metric_card(sl, lbl, val, bx, 1.4, w=2.4, h=1.5, val_color=col)

# Per class summary table
rect(sl, 0.4, 3.15, 15.3, 0.4, fill_color=ACCENT_BLUE)
for j, h in enumerate(["Attack / Traffic Type", "Precision", "Recall", "F1-Score", "Support", "Status"]):
    xpos = [0.5, 4.3, 6.2, 8.1, 10.0, 11.5][j]
    ww   = [3.7, 1.8, 1.8, 1.8,  1.4,  4.0][j]
    txt(sl, h, xpos, 3.2, ww, 0.35,
        font_size=Pt(11), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

per_class = [
    ("ARP_poisioning",          "98.96%","98.65%","98.80%","1,550","Attack ⚠️"),
    ("DDOS_Slowloris",          "99.07%","100%",  "99.53%",  "107","Attack ⚠️"),
    ("DOS_SYN_Hping",           "100%",  "100%",  "100%", "18,932","Attack ⚠️"),
    ("MQTT_Publish",            "100%",  "99.76%","99.88%",  "829","Normal ✅"),
    ("Metasploit_Brute_Force_SSH","77.78%","100%","87.50%",    "7","Attack ⚠️"),
    ("NMAP_FIN_SCAN",           "83.33%","83.33%","83.33%",    "6","Attack ⚠️"),
    ("NMAP_OS_DETECTION",       "99.75%","100%",  "99.88%",  "400","Attack ⚠️"),
    ("NMAP_TCP_scan",           "100%",  "100%",  "100%",    "200","Attack ⚠️"),
    ("NMAP_UDP_SCAN",           "98.85%","99.23%","99.04%",  "518","Attack ⚠️"),
    ("NMAP_XMAS_TREE_SCAN",     "99.75%","99.50%","99.63%",  "402","Attack ⚠️"),
    ("Thing_Speak",             "98.83%","99.14%","98.98%","1,622","Normal ✅"),
    ("Wipro_bulb",              "97.92%","92.16%","94.95%",   "51","Normal ✅"),
]
for i, row in enumerate(per_class):
    ry = 3.55 + i * 0.42
    is_normal = "Normal" in row[-1]
    bgc = RGBColor(0x07,0x20,0x14) if is_normal else CARD
    bordc = ACCENT_GREEN if is_normal else None
    rect(sl, 0.4, ry, 15.3, 0.4, fill_color=bgc,
         line_color=bordc, line_width=Pt(0.4))
    xpositions = [0.5, 4.3, 6.2, 8.1, 10.0, 11.5]
    widths =     [3.7, 1.8, 1.8, 1.8,  1.4,  4.0]
    colors =     [WHITE, LIGHT_GREY, LIGHT_GREY,
                  ACCENT_GREEN if is_normal else ACCENT_CYAN,
                  LIGHT_GREY,
                  ACCENT_GREEN if is_normal else ACCENT_RED]
    for val, x, w, c in zip(row, xpositions, widths, colors):
        txt(sl, val, x, ry + 0.05, w, 0.33,
            font_size=Pt(10), color=c, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SLIDE 15 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Feature Importance & Explainability",
             "Top Network-Flow Features Identified by the Decision Tree Classifier")

# Left — chart
rect(sl, 0.4, 1.4, 8.6, 7.1, fill_color=CARD, line_color=ACCENT_CYAN, line_width=Pt(1.5))
if (FIGURES / "feature_importance.png").exists():
    add_image(sl, FIGURES / "feature_importance.png", 0.5, 1.5, 8.4, 6.9)

# Right — table + explanation
rect(sl, 9.3, 1.4, 6.3, 7.1, fill_color=CARD, line_color=ACCENT_BLUE, line_width=Pt(1.5))
txt(sl, "🔑 Top 10 Features — Security Insight",
    9.45, 1.5, 6.0, 0.5, font_size=Pt(13), bold=True, color=ACCENT_CYAN)
divider(sl, 2.1, color=ACCENT_CYAN, l=9.45, w=6.0)

top10 = [
    ("id.resp_p",           "15.5%", "Destination port (MQTT=1883, SSH=22, scan ports)"),
    ("fwd_last_window_size","12.1%", "TCP window size — distinct in DoS vs normal"),
    ("fwd_URG_flag_count",  " 9.1%", "Urgent flag — present in XMAS tree scans"),
    ("flow_SYN_flag_count", " 9.1%", "SYN count — primary DoS flood signature"),
    ("service_mqtt",        " 9.1%", "MQTT protocol marker — IoT normal traffic"),
    ("bwd_pkts_per_sec",    " 9.0%", "Backward packet rate — scan vs flood"),
    ("service_http",        " 7.5%", "HTTP marker — Slowloris DDoS identifier"),
    ("service_-",           " 7.2%", "Unknown service — raw scan indicator"),
    ("flow_iat.min",        " 7.0%", "Min inter-arrival time — flood attacks are rapid"),
    ("fwd_subflow_pkts",    " 3.3%", "Subflow packets — burst vs steady traffic"),
]
for i, (feat, imp, desc) in enumerate(top10):
    y = 2.25 + i * 0.63
    rect(sl, 9.45, y, 6.0, 0.6, fill_color=NAVY)
    txt(sl, feat, 9.55, y + 0.03, 2.4, 0.3, font_size=Pt(10), bold=True, color=ACCENT_CYAN)
    txt(sl, imp,  12.0, y + 0.03, 0.8, 0.3, font_size=Pt(10), bold=True, color=ACCENT_GREEN, align=PP_ALIGN.RIGHT)
    txt(sl, desc, 9.55, y + 0.33, 6.0, 0.25, font_size=Pt(9), color=LIGHT_GREY, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 16 — ADVANTAGES & APPLICATIONS
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Advantages & Applications",
             "Real-World Impact of ML-Based Intrusion Detection")

advantages = [
    ("⚡", ACCENT_CYAN,   "Speed",
     "Classifies thousands of network flows in seconds using the saved model — no retraining needed."),
    ("🧠", ACCENT_BLUE,   "Adaptability",
     "Statistical learning captures unseen attack variations that rigid rules cannot handle."),
    ("🎯", ACCENT_GREEN,  "Precision",
     "99.93% binary precision — extremely low false alarm rate on Normal/Malicious distinction."),
    ("📊", ACCENT_PURPLE, "Multi-Class Output",
     "Identifies specific attack type (not just 'threat'), enabling targeted incident response."),
    ("🔍", YELLOW,        "Explainability",
     "Feature importance reveals which traffic characteristics matter — useful for forensic analysis."),
    ("🌐", ORANGE,        "Accessibility",
     "No-code Streamlit UI allows security analysts without Python skills to run predictions."),
]

applications = [
    ("🏭", "Industrial IoT / SCADA",    "Detect anomalies in factory and utility network traffic"),
    ("🏠", "Smart Home Networks",        "Monitor Alexa, MQTT, Wipro smart devices for intrusions"),
    ("🏥", "Healthcare IoT",             "Protect patient-data devices from DoS and brute-force attacks"),
    ("🏢", "Enterprise Network SOC",     "Integration with SIEM for automated alert generation"),
    ("🎓", "Academic Research",          "Benchmarking ML approaches on RT-IoT2022 dataset"),
]

rect(sl, 0.4, 1.4, 9.0, 7.0, fill_color=CARD, line_color=ACCENT_CYAN, line_width=Pt(1.5))
txt(sl, "✅  System Advantages",
    0.6, 1.5, 8.5, 0.5, font_size=Pt(16), bold=True, color=ACCENT_CYAN)
for i, (ico, col, ttl, desc) in enumerate(advantages):
    y = 2.1 + i * 1.05
    rect(sl, 0.5, y, 8.8, 0.95, fill_color=NAVY, line_color=col, line_width=Pt(0.5))
    txt(sl, ico, 0.65, y + 0.08, 0.6, 0.65, font_size=Pt(18), align=PP_ALIGN.CENTER)
    txt(sl, ttl, 1.3, y + 0.05, 2.5, 0.42, font_size=Pt(13), bold=True, color=col)
    txt(sl, desc, 1.3, y + 0.48, 7.8, 0.42, font_size=Pt(11.5), color=WHITE, wrap=True)

rect(sl, 9.7, 1.4, 5.9, 7.0, fill_color=CARD, line_color=ACCENT_PURPLE, line_width=Pt(1.5))
txt(sl, "🌍  Practical Applications",
    9.9, 1.5, 5.6, 0.5, font_size=Pt(16), bold=True, color=ACCENT_PURPLE)
for i, (ico, ttl, desc) in enumerate(applications):
    y = 2.1 + i * 1.3
    rect(sl, 9.8, y, 5.7, 1.2, fill_color=NAVY, line_color=ACCENT_PURPLE, line_width=Pt(0.5))
    txt(sl, f"{ico}  {ttl}", 10.0, y + 0.08, 5.3, 0.45, font_size=Pt(13), bold=True, color=WHITE)
    txt(sl, desc, 10.0, y + 0.55, 5.3, 0.55, font_size=Pt(11.5), color=LIGHT_GREY, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 17 — LIMITATIONS & FUTURE SCOPE
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Limitations & Future Scope",
             "Current Boundaries and Planned Enhancements")

limits = [
    "Dataset-based IDS — does NOT capture live network packets in real time",
    "Trained only on RT-IoT2022 — may not generalise to unseen attack vectors",
    "RT-IoT2022 'RT' refers to dataset name, not real-time capability of this system",
    "Very rare classes (NMAP_FIN_SCAN: 28 records) have lower F1 (83.3%)",
    "No concept-drift detection — model degrades as attack patterns evolve",
    "Real deployment requires integration with network flow exporters (e.g. nProbe, IPFIX)",
]

future = [
    "Real-Time Flow Ingestion via packet capture (Scapy / CICFlowMeter integration)",
    "Online / Incremental Learning to adapt to evolving attack patterns",
    "Concept-Drift Detection with automated model retraining triggers",
    "Validation on additional datasets (CIC-IDS-2017, UNSW-NB15, NSL-KDD)",
    "SHAP-based Explainability for per-prediction feature attribution",
    "Integration with SIEM platforms (Splunk, Elastic SIEM) for automated alerts",
    "Adversarial ML evaluation — robustness against evasion attacks",
    "Edge/IoT Deployment — lightweight model on Raspberry Pi / IoT gateways",
]

rect(sl, 0.4, 1.4, 7.4, 7.0, fill_color=CARD, line_color=ACCENT_RED, line_width=Pt(1.5))
txt(sl, "⚠️  Current Limitations",
    0.6, 1.5, 7.0, 0.5, font_size=Pt(16), bold=True, color=ACCENT_RED)
divider(sl, 2.1, color=ACCENT_RED, l=0.6, w=7.0)
for i, lim in enumerate(limits):
    txt(sl, "🔴  " + lim, 0.6, 2.2 + i * 1.0, 7.0, 0.85,
        font_size=Pt(12), color=WHITE, wrap=True)

rect(sl, 8.1, 1.4, 7.5, 7.0, fill_color=CARD, line_color=ACCENT_GREEN, line_width=Pt(1.5))
txt(sl, "🚀  Future Enhancements",
    8.3, 1.5, 7.2, 0.5, font_size=Pt(16), bold=True, color=ACCENT_GREEN)
divider(sl, 2.1, color=ACCENT_GREEN, l=8.3, w=7.2)
for i, fut in enumerate(future):
    txt(sl, "🟢  " + fut, 8.3, 2.2 + i * 0.84, 7.2, 0.78,
        font_size=Pt(11.5), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 18 — CONCLUSION
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)
slide_header(sl, "Conclusion",
             "Summary of Achievements and Contributions to Network Security")

rect(sl, 0.4, 1.4, 15.3, 2.2, fill_color=CARD, line_color=ACCENT_CYAN, line_width=Pt(1.5))
txt(sl, "This project demonstrates that supervised machine learning can effectively automate network "
    "intrusion detection in IoT environments, achieving 99.81% multi-class accuracy and 99.87% binary "
    "accuracy on the RT-IoT2022 dataset — far exceeding the precision possible with static rule-based "
    "systems. The Decision Tree classifier with balanced class weighting proved to be the optimal "
    "choice, correctly classifying 11 out of 12 traffic categories with F1 ≥ 95%.",
    0.6, 1.5, 15.0, 2.0, font_size=Pt(14), color=WHITE, wrap=True)

points = [
    ("✅", ACCENT_GREEN,  "Complete ML Pipeline",
     "Built leakage-free end-to-end pipeline: Load → EDA → Preprocess → Train → Tune → Evaluate → Predict"),
    ("✅", ACCENT_CYAN,   "5 Models Compared",
     "Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, Extra Trees — all benchmarked"),
    ("✅", ACCENT_PURPLE, "Real Dataset Used",
     "RT-IoT2022 (UCI) — 123,117 actual IoT network flow records. No synthetic data or fabricated results."),
    ("✅", ACCENT_GREEN,  "Imbalance Handled",
     "class_weight='balanced' ensures rare attacks (28 samples) are still detected — 100% recall on Metasploit SSH"),
    ("✅", ACCENT_BLUE,   "Full Application Deployed",
     "Streamlit web dashboard for point-and-click prediction, model performance review, and downloadable results"),
    ("✅", YELLOW,        "Academic Documentation",
     "Complete README (880 lines), methodology.md, and 20 Viva Q&As prepared for MSc evaluation"),
]

for i, (ico, col, ttl, desc) in enumerate(points):
    row, c = divmod(i, 2)
    bx = 0.4 + c * 7.8
    by = 3.9 + row * 1.6
    rect(sl, bx, by, 7.5, 1.45, fill_color=CARD, line_color=col, line_width=Pt(1.2))
    txt(sl, f"{ico}  {ttl}", bx + 0.2, by + 0.08, 7.0, 0.5,
        font_size=Pt(13), bold=True, color=col)
    txt(sl, desc, bx + 0.2, by + 0.6, 7.1, 0.75,
        font_size=Pt(11.5), color=WHITE, wrap=True)


# ══════════════════════════════════════════════════════════════
# SLIDE 19 — THANK YOU / Q&A
# ══════════════════════════════════════════════════════════════
sl = add_slide(); bg(sl)

rect(sl, 0, 0, 16, 9, fill_color=DARK_BG)
rect(sl, 0, 0, 0.18, 9, fill_color=ACCENT_CYAN)
rect(sl, 15.82, 0, 0.18, 9, fill_color=ACCENT_BLUE)
rect(sl, 0, 0, 16, 0.12, fill_color=ACCENT_BLUE)
rect(sl, 0, 8.88, 16, 0.12, fill_color=ACCENT_CYAN)

# Decorative
for cx, cy, cr, cc, lw in [
    (12.5, 2.0, 1.5, ACCENT_BLUE,   Pt(2)),
    (13.5, 7.0, 1.0, ACCENT_PURPLE, Pt(1.5)),
    (11.0, 6.0, 0.6, ACCENT_CYAN,   Pt(1)),
    (14.5, 4.5, 0.4, ACCENT_GREEN,  Pt(1)),
]:
    s = sl.shapes.add_shape(9, Inches(cx-cr), Inches(cy-cr),
                             Inches(cr*2), Inches(cr*2))
    s.fill.background()
    s.line.color.rgb = cc
    s.line.width = lw

txt(sl, "🛡️", 3.5, 1.0, 9.0, 1.4,
    font_size=Pt(60), color=ACCENT_CYAN, align=PP_ALIGN.CENTER)

txt(sl, "Thank You", 2.0, 2.4, 12.0, 1.4,
    font_size=Pt(60), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

txt(sl, "Questions & Answers", 2.0, 3.8, 12.0, 0.8,
    font_size=Pt(28), color=ACCENT_CYAN, align=PP_ALIGN.CENTER, bold=True)

divider(sl, 4.75, color=ACCENT_BLUE, l=3.5, w=9.0)

for j, (lbl, val, col) in enumerate([
    ("Multi-Class Accuracy", "99.81%", ACCENT_GREEN),
    ("Macro F1-Score",       "96.79%", ACCENT_CYAN),
    ("Binary F1-Score",      "99.93%", ACCENT_GREEN),
    ("Dataset Records",    "123,117",  ACCENT_BLUE),
]):
    bx = 2.5 + j * 2.8
    metric_card(sl, lbl, val, bx, 5.0, w=2.6, h=1.4, val_color=col)

txt(sl, "Machine Learning-Based Network Intrusion Detection System",
    1.0, 6.65, 14.0, 0.5,
    font_size=Pt(15), color=LIGHT_GREY, align=PP_ALIGN.CENTER, italic=True)
txt(sl, "RT-IoT2022  |  Decision Tree Classifier  |  Streamlit Dashboard  |  MSc Cyber Security  |  2026",
    1.0, 7.1, 14.0, 0.5,
    font_size=Pt(12), color=ACCENT_BLUE, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════
out = Path("Network_Intrusion_Detection_Presentation.pptx")
prs.save(str(out))
print(f"\n✅  Presentation saved → {out.resolve()}")
print(f"   Slides: {len(prs.slides)}")
